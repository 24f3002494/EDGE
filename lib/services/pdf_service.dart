// lib/services/pdf_service.dart
//
// Uses syncfusion_flutter_pdf for text extraction.
// Real API: PdfDocument(inputBytes: bytes) → PdfTextExtractor(doc).extractText()
// This is a synchronous call wrapped in a Future for use in async contexts.

import 'dart:io';
import 'package:syncfusion_flutter_pdf/pdf.dart';

class PdfService {
  /// Extracts all plain text from a PDF file at [path].
  /// Returns the full concatenated text across all pages.
  Future<String> extractText(String path) async {
    final bytes = await File(path).readAsBytes();
    final document = PdfDocument(inputBytes: bytes);

    // PdfTextExtractor.extractText() returns all pages as one string
    final text = PdfTextExtractor(document).extractText();

    document.dispose();
    return text.trim();
  }
}