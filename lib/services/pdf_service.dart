// lib/services/pdf_service.dart
//
// Multi-strategy PDF text extraction designed for complex academic papers.
//
// Strategy pipeline (per page):
//   1. Syncfusion text extraction  → fast, works for normal text
//   2. Unicode math normalisation  → maps ∑ α β → "sum" "alpha" "beta" etc.
//   3. Quality gate                → detects garbled / image-only pages
//   4. ML Kit OCR fallback         → renders page → image → OCR (handles
//      printed math, figures with labels, two-column layouts, Type-3 fonts)
//
// Dependencies needed in pubspec.yaml:
//   pdfrx: ^1.0.78
//   google_mlkit_text_recognition: ^0.13.0

import 'dart:io';
import 'dart:math';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:syncfusion_flutter_pdf/pdf.dart' as sf;
import 'package:pdfrx/pdfrx.dart' as pdfrx;
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';
import 'package:path_provider/path_provider.dart';

class PdfService {
  // ── Render quality ───────────────────────────────────────────────────────
  /// 2.0× gives ~144 DPI on a 72pt page — good balance between OCR accuracy
  /// and memory. Increased from 1.5 which was below ML Kit's recommended minimum.
  static const double _renderScale = 2.0;

  // ── Quality-gate thresholds ──────────────────────────────────────────────
  static const int _minUsableChars = 40;
  static const double _maxGarbageRatio = 0.12;

  // ── Page cap ─────────────────────────────────────────────────────────────
  /// Maximum pages to process. Prevents OOM on very long documents.
  static const int _maxPages = 30;

  // ── OCR page cap ─────────────────────────────────────────────────────────
  /// OCR is expensive; only fall back for the first N pages where text is bad.
  static const int _maxOcrPages = 8;

  // ── Singleton OCR engine (reused across pages) ───────────────────────────
  final TextRecognizer _ocr =
      TextRecognizer(script: TextRecognitionScript.latin);

  /// Extracts all text from a PDF at [path], page by page.
  /// Returns a single string with page separators.
  Future<String> extractText(String path) async {
    final bytes = await File(path).readAsBytes();
    final sfDoc = sf.PdfDocument(inputBytes: bytes);
    final pageCount = sfDoc.pages.count;
    final buffer = StringBuffer();

    int ocrPagesUsed = 0;

    for (int i = 0; i < min(pageCount, _maxPages); i++) {
      final pageLabel = 'Page ${i + 1}';
      String pageText = '';

      // ── Step 1: Syncfusion extraction ─────────────────────────────────
      try {
        pageText = sf.PdfTextExtractor(sfDoc)
            .extractText(startPageIndex: i, endPageIndex: i)
            .trim();
      } catch (_) {
        // No text layer on this page.
      }

      // ── Step 2: Normalise Unicode math symbols ─────────────────────────
      pageText = _normaliseMath(pageText);

      // ── Step 3: Quality gate → OCR fallback if needed ─────────────────
      if (_needsOcr(pageText) && ocrPagesUsed < _maxOcrPages) {
        ocrPagesUsed++;
        try {
          final ocrResult = await _ocrPage(path, i);
          if (_usableLength(ocrResult) > _usableLength(pageText)) {
            pageText = _normaliseMath(ocrResult);
          }
        } catch (e) {
          debugPrint('[PdfService] OCR failed for $pageLabel: $e');
        }
      }

      // ── Step 4: Final clean-up ─────────────────────────────────────────
      pageText = _cleanText(pageText);

      if (pageText.isNotEmpty) {
        if (buffer.isNotEmpty) buffer.write('\n\n');
        buffer.write('[$pageLabel]\n$pageText');
      }
    }

    sfDoc.dispose();
    return buffer.toString().trim();
  }

  /// Call this when the service is no longer needed to release ML Kit resources.
  Future<void> dispose() async {
    await _ocr.close();
  }

  // ══════════════════════════════════════════════════════════════════════════
  //  OCR helpers
  // ══════════════════════════════════════════════════════════════════════════

  Future<String> _ocrPage(String pdfPath, int zeroBasedPageIndex) async {
    final pdfDoc = await pdfrx.PdfDocument.openFile(pdfPath);
    try {
      final page = pdfDoc.pages[zeroBasedPageIndex];
      final renderWidth = (page.width * _renderScale).round();
      final renderHeight = (page.height * _renderScale).round();

      final pdfImage = await page.render(
        width: renderWidth,
        height: renderHeight,
        backgroundColor: Colors.white,
      );
      if (pdfImage == null) return '';

      ui.Image? uiImage;
      try {
        uiImage = await pdfImage.createImage();
        final byteData =
            await uiImage.toByteData(format: ui.ImageByteFormat.png);
        if (byteData == null) return '';
        final pngBytes = byteData.buffer.asUint8List();

        final tmpDir = await getTemporaryDirectory();
        final tmpFile = File(
            '${tmpDir.path}/pdf_ocr_p${zeroBasedPageIndex}_${DateTime.now().millisecondsSinceEpoch}.png');
        await tmpFile.writeAsBytes(pngBytes);

        try {
          final inputImage = InputImage.fromFile(tmpFile);
          final result = await _ocr.processImage(inputImage);
          return result.text;
        } finally {
          // Always clean up the temp PNG.
          if (await tmpFile.exists()) await tmpFile.delete();
        }
      } finally {
        // FIX: uiImage was never disposed in the original code. On large PDFs
        // this leaks the decoded bitmap memory for every OCR page, causing
        // crashes on PDFs with many image-based pages.
        uiImage?.dispose();
        // pdfImage does not expose a dispose method in pdfrx but releasing
        // the uiImage is the critical step since it holds the GPU-decoded bitmap.
      }
    } finally {
      await pdfDoc.dispose();
    }
  }

  // ══════════════════════════════════════════════════════════════════════════
  //  Quality gate
  // ══════════════════════════════════════════════════════════════════════════

  bool _needsOcr(String text) {
    if (text.length < _minUsableChars) return true;
    final garbageCount = text.runes
        .where((r) =>
            r == 0xFFFD ||
            (r < 0x20 && r != 0x0A && r != 0x0D && r != 0x09) ||
            (r >= 0xE000 && r <= 0xF8FF))
        .length;
    return garbageCount / text.length > _maxGarbageRatio;
  }

  int _usableLength(String text) =>
      text.replaceAll(RegExp(r'\s'), '').length;

  // ══════════════════════════════════════════════════════════════════════════
  //  Unicode maths normalisation
  // ══════════════════════════════════════════════════════════════════════════

  static final Map<String, String> _mathMap = {
    // ── Greek lowercase ────────────────────────────────────────────────────
    'α': 'alpha', 'β': 'beta',   'γ': 'gamma',   'δ': 'delta',
    'ε': 'epsilon','ζ': 'zeta',  'η': 'eta',      'θ': 'theta',
    'ι': 'iota',  'κ': 'kappa',  'λ': 'lambda',   'μ': 'mu',
    'ν': 'nu',    'ξ': 'xi',     'ο': 'omicron',  'π': 'pi',
    'ρ': 'rho',   'σ': 'sigma',  'ς': 'sigma',    'τ': 'tau',
    'υ': 'upsilon','φ': 'phi',   'χ': 'chi',      'ψ': 'psi',
    'ω': 'omega',
    // ── Greek uppercase ────────────────────────────────────────────────────
    'Α': 'Alpha', 'Β': 'Beta',   'Γ': 'Gamma',   'Δ': 'Delta',
    'Ε': 'Epsilon','Ζ': 'Zeta',  'Η': 'Eta',     'Θ': 'Theta',
    'Ι': 'Iota',  'Κ': 'Kappa',  'Λ': 'Lambda',  'Μ': 'Mu',
    'Ν': 'Nu',    'Ξ': 'Xi',     'Ο': 'Omicron', 'Π': 'Pi',
    'Ρ': 'Rho',   'Σ': 'Sigma',  'Τ': 'Tau',     'Υ': 'Upsilon',
    'Φ': 'Phi',   'Χ': 'Chi',    'Ψ': 'Psi',     'Ω': 'Omega',
    // ── Operators ─────────────────────────────────────────────────────────
    '∑': 'sum',    '∏': 'product', '∫': 'integral', '∬': 'double_integral',
    '∂': 'd',      '∇': 'nabla',   '√': 'sqrt',     '∛': 'cbrt',
    '∞': 'inf',    '±': '+/-',     '∓': '-/+',      '×': '*',
    '÷': '/',      '·': '*',       '∘': 'compose',  '⊗': 'tensor',
    '⊕': 'oplus',  '⊖': 'ominus', '⊙': 'odot',
    // ── Relations ─────────────────────────────────────────────────────────
    '≈': '≈',  '≠': '!=',  '≡': '≡',  '≜': ':=',
    '≤': '<=', '≥': '>=',  '≪': '<<', '≫': '>>',
    '∝': 'proportional_to', '∼': '~',
    // ── Logic / sets ──────────────────────────────────────────────────────
    '∈': 'in',   '∉': 'not_in', '⊂': 'subset', '⊃': 'superset',
    '⊆': 'subseteq','⊇': 'supseteq',
    '∩': 'intersect','∪': 'union',
    '∀': 'forall','∃': 'exists','∄': 'not_exists',
    '¬': 'not',  '∧': 'and',   '∨': 'or',    '⊨': 'models',
    '∅': 'empty_set',
    // ── Arrows ────────────────────────────────────────────────────────────
    '→': '->',  '←': '<-',  '↔': '<->',
    '⇒': '=>',  '⇐': '<=',  '⇔': '<=>',
    '↑': 'up',  '↓': 'down','↦': 'mapsto',
    '⟶': '->',  '⟵': '<-', '⟷': '<->',
    // ── Blackboard bold ───────────────────────────────────────────────────
    'ℝ': 'R', 'ℤ': 'Z', 'ℚ': 'Q', 'ℕ': 'N',
    'ℂ': 'C', 'ℙ': 'P', 'ℍ': 'H', '𝔼': 'E',
    // ── Subscript digits ──────────────────────────────────────────────────
    '₀': '_0','₁': '_1','₂': '_2','₃': '_3','₄': '_4',
    '₅': '_5','₆': '_6','₇': '_7','₈': '_8','₉': '_9',
    // ── Superscript digits ────────────────────────────────────────────────
    '⁰': '^0','¹': '^1','²': '^2','³': '^3','⁴': '^4',
    '⁵': '^5','⁶': '^6','⁷': '^7','⁸': '^8','⁹': '^9',
    // ── Subscript letters ─────────────────────────────────────────────────
    'ᵢ': '_i','ⱼ': '_j','ₖ': '_k','ₗ': '_l','ₘ': '_m',
    'ₙ': '_n','ₒ': '_o','ₚ': '_p','ᵣ': '_r','ₛ': '_s',
    'ₜ': '_t','ᵤ': '_u','ᵥ': '_v','ₓ': '_x',
    // ── Superscript letters ───────────────────────────────────────────────
    'ᵀ': '^T','ᵃ': '^a','ᵇ': '^b','ᶜ': '^c','ᵈ': '^d',
    'ᵉ': '^e','ⁱ': '^i','ⁿ': '^n','ᵒ': '^o','ʳ': '^r',
    // ── Common fractions ──────────────────────────────────────────────────
    '½': '1/2','⅓': '1/3','¼': '1/4','¾': 'r3/4',
    '⅛': '1/8','⅜': '3/8','⅝': '5/8','⅞': '7/8',
    // ── Miscellaneous ─────────────────────────────────────────────────────
    '‖': '||',
    '⌊': 'floor(', '⌋': ')',
    '⌈': 'ceil(',  '⌉': ')',
    '｜': '|',
    '−': '-', '–': '-', '—': '-',
    '…': '...',
    '′': "'", '″': "''", '‴': "'''",
    '°': 'deg', '℃': 'C', '℉': 'F',
    'ẋ': 'x_dot', 'ẍ': 'x_ddot',
    'ṡ': 's_dot', 'ḣ': 'h_dot',
  };

  static final RegExp _mathRegex = RegExp(
    _mathMap.keys.map(RegExp.escape).join('|'),
  );

  String _normaliseMath(String text) {
    if (text.isEmpty) return text;
    return text.replaceAllMapped(_mathRegex, (m) {
      return _mathMap[m.group(0)] ?? m.group(0)!;
    });
  }

  // ══════════════════════════════════════════════════════════════════════════
  //  Post-extraction text clean-up
  // ══════════════════════════════════════════════════════════════════════════

  String _cleanText(String text) {
    return text
        .replaceAll(RegExp(r'[\uE000-\uF8FF]'), '')
        .replaceAll('\uFFFD', '')
        .replaceAll('\u0000', '')
        .replaceAll(RegExp(r'\n{3,}'), '\n\n')
        .replaceAllMapped(
            RegExp(r'^\s*.\s*$', multiLine: true),
            (m) => m.group(0)!.trim().length <= 1 ? '' : m.group(0)!)
        .replaceAll(RegExp(r'-\n(?=[a-z])'), '')
        .replaceAll(RegExp(r'[ \t]{2,}'), ' ')
        .trim();
  }
}