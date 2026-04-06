// lib/services/chunker_service.dart

class ChunkerService {
  final int chunkSize;    // words per chunk
  final int overlapSize; // words of overlap between chunks

  const ChunkerService({
    this.chunkSize = 400,
    this.overlapSize = 50,
  });

  /// Splits [text] into overlapping word-based chunks.
  /// Returns a list of chunk strings.
  List<String> chunk(String text) {
    if (text.trim().isEmpty) return [];

    // Normalise whitespace
    final words = text
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim()
        .split(' ');

    if (words.length <= chunkSize) return [words.join(' ')];

    final chunks = <String>[];
    int start = 0;

    while (start < words.length) {
      final end = (start + chunkSize).clamp(0, words.length);
      chunks.add(words.sublist(start, end).join(' '));
      if (end == words.length) break;
      start += chunkSize - overlapSize;
    }

    return chunks;
  }
}