// lib/services/chunker_service.dart
//
// Academic-aware text chunker.
//
// Improvements over the naïve word-window approach:
//
//  1. Section / paragraph boundary awareness
//     Prefers to split at blank lines, numbered headings, and "Abstract /
//     Introduction / …" section markers rather than mid-sentence.
//
//  2. Equation preservation
//     Lines that look like standalone equations are tagged with [Equation] and
//     fused with their preceding paragraph so the LLM sees the surrounding
//     context. Crucially, the neighbouring paragraphs are NOT duplicated into
//     the output — the previous implementation added both prev and next as
//     full copies which tripled chunk counts on math-heavy papers and caused
//     OOM crashes on PDFs > 1 MB.
//
//  3. Configurable overlap
//     Overlap is measured in words and applies across semantic paragraph
//     boundaries so context windows stay coherent.

class ChunkerService {
  final int chunkSize;   // target words per chunk
  final int overlapSize; // words of overlap

  const ChunkerService({
    this.chunkSize = 350,
    this.overlapSize = 60,
  });

  // ── Public API ─────────────────────────────────────────────────────────

  /// Splits [text] into overlapping, semantically-aware chunks.
  List<String> chunk(String text) {
    if (text.trim().isEmpty) return [];

    // 1. Split into paragraphs (double newline, section headings, page tags).
    final paragraphs = _splitIntoParagraphs(text);

    // 2. Tag equation paragraphs and fuse them with their predecessor.
    final fused = _fuseEquationParagraphs(paragraphs);

    // 3. Slide a word-window over the fused paragraphs, respecting paragraph
    //    ends as preferred break points.
    return _buildChunks(fused);
  }

  // ── Step 1 – Paragraph splitting ──────────────────────────────────────

  static final RegExp _sectionHeading = RegExp(
    r'^(\d+\.?\s+[A-Z]|'
    r'Abstract|Introduction|'
    r'Related Work|Background|'
    r'Methodology|Method|'
    r'Experiments?|Results?|'
    r'Discussion|Conclusion|'
    r'References?|Appendix)',
    multiLine: true,
    caseSensitive: false,
  );

  List<String> _splitIntoParagraphs(String text) {
    final marked = text.replaceAllMapped(
        _sectionHeading, (m) => '\n\n${m.group(0)}');

    return marked
        .split(RegExp(r'\n\s*\n'))
        .map((p) => p.replaceAll(RegExp(r'\s+'), ' ').trim())
        .where((p) => p.isNotEmpty)
        .toList();
  }

  // ── Step 2 – Fuse equation paragraphs with their predecessor ──────────
  //
  // FIX: The original implementation replaced the equation paragraph with a
  // string that embedded both the full prev AND next paragraph text. This
  // caused every paragraph adjacent to an equation to appear twice in the
  // word pool, easily doubling or tripling total word count on research papers
  // full of inline math. The fix is to simply tag the equation paragraph and
  // merge it with only the immediately preceding paragraph (in-place), so no
  // content is duplicated.

  bool _isEquation(String text) {
    // A paragraph is equation-like if it is short (< 20 words) and contains
    // math operators or normalised math keywords.
    final wordCount = text.split(' ').length;
    if (wordCount > 20) return false;
    return RegExp(
      r'(=|\+|\-|\*|\/|\^|sum|integral|sqrt|nabla|sigma|alpha|beta|delta|theta|lambda)',
      caseSensitive: false,
    ).hasMatch(text);
  }

  List<String> _fuseEquationParagraphs(List<String> paras) {
    if (paras.isEmpty) return paras;

    final result = <String>[];

    for (int i = 0; i < paras.length; i++) {
      final current = paras[i];

      if (_isEquation(current)) {
        if (result.isNotEmpty) {
          // Append the equation tag to the previous paragraph instead of
          // creating a standalone entry. This keeps them in the same chunk
          // without duplicating any surrounding text.
          result[result.length - 1] =
              '${result.last} [Equation: $current]';
        } else {
          // No predecessor yet — just tag it and keep it.
          result.add('[Equation: $current]');
        }
      } else {
        result.add(current);
      }
    }

    return result;
  }

  // ── Step 3 – Sliding window over paragraphs ────────────────────────────

  List<String> _buildChunks(List<String> paragraphs) {
    final allWords = <String>[];
    final boundaryIndices = <int>{0};

    for (final para in paragraphs) {
      final words = para.split(' ').where((w) => w.isNotEmpty).toList();
      boundaryIndices.add(allWords.length);
      allWords.addAll(words);
    }

    if (allWords.length <= chunkSize) return [allWords.join(' ')];

    final chunks = <String>[];
    int start = 0;

    while (start < allWords.length) {
      int idealEnd = (start + chunkSize).clamp(0, allWords.length);

      // Try to snap idealEnd to the nearest paragraph boundary within ±20 %.
      final tolerance = (chunkSize * 0.2).round();
      int bestBoundary = idealEnd;
      int minDist = tolerance + 1;

      for (final b in boundaryIndices) {
        if (b > start && b <= idealEnd + tolerance) {
          final dist = (b - idealEnd).abs();
          if (dist < minDist) {
            minDist = dist;
            bestBoundary = b;
          }
        }
      }

      final end = bestBoundary.clamp(0, allWords.length);
      chunks.add(allWords.sublist(start, end).join(' '));

      if (end == allWords.length) break;

      start = (end - overlapSize).clamp(0, allWords.length);
    }

    return chunks;
  }
}