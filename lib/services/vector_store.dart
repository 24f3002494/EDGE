// lib/services/vector_store.dart

class VectorStore {
  final List<_Entry> _entries = [];

  bool get isEmpty => _entries.isEmpty;
  int get length => _entries.length;

  /// Adds a [chunk] text with its pre-computed [embedding] to the store.
  void add(String chunk, List<double> embedding) {
    _entries.add(_Entry(chunk: chunk, embedding: embedding));
  }

  /// Clears all stored entries.
  void clear() => _entries.clear();

  /// Returns the [topK] chunks most similar to [queryEmbedding].
  /// Both the stored embeddings and the query embedding must be L2-normalised
  /// (done in EmbeddingService) so cosine similarity == dot product.
  List<SearchResult> search(List<double> queryEmbedding, String query, {int topK = 5}) {
  final scored = _entries.map((e) {
    final semanticScore = _dot(queryEmbedding, e.embedding);

    // keyword boost
    final keywordScore = _keywordMatch(query, e.chunk);

    final finalScore = semanticScore * 0.7 + keywordScore * 0.3;

    return SearchResult(chunk: e.chunk, score: finalScore);
  }).toList();

  scored.sort((a, b) => b.score.compareTo(a.score));
  return scored.take(topK).toList();
}


double _keywordMatch(String query, String text) {
  final qWords = query.toLowerCase().split(' ');
  final tWords = text.toLowerCase();

  int matches = 0;
  for (final w in qWords) {
    if (tWords.contains(w)) matches++;
  }

  return matches / (qWords.length + 1);
}

  double _dot(List<double> a, List<double> b) {
    assert(a.length == b.length);
    double sum = 0;
    for (int i = 0; i < a.length; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  }
}

class _Entry {
  final String chunk;
  final List<double> embedding;
  const _Entry({required this.chunk, required this.embedding});
}

class SearchResult {
  final String chunk;
  final double score;
  const SearchResult({required this.chunk, required this.score});
}