// lib/services/llm_service.dart

import 'package:llamadart/llamadart.dart';

class LlmService {
  LlamaEngine? _engine;
  bool get isLoaded => _engine != null;

  /// Loads the GGUF model from [modelPath].
  Future<void> loadModel(String modelPath) async {
    await _engine?.dispose();
    _engine = null;
    _engine = LlamaEngine(LlamaBackend());
    await _engine!.loadModel(modelPath);
  }

  /// Streams raw token completions for a plain [prompt].
  Stream<String> generate(String prompt) {
    if (_engine == null) {
      throw StateError('Model not loaded. Call loadModel() first.');
    }
    return _engine!.generate(prompt);
  }

  /// Streams a RAG answer using ChatSession (handles prompt templating automatically).
  Stream<String> chat(List<String> contextChunks, String question) async* {
    if (_engine == null) {
      throw StateError('Model not loaded. Call loadModel() first.');
    }

    final contextBlock = contextChunks
        .asMap()
        .entries
        .map((e) => '[${e.key + 1}] ${e.value.trim()}')
        .join('\n\n');

    // ChatSession manages system prompt + conversation history
    final session = ChatSession(
      _engine!,
      systemPrompt:
          'You are a helpful study assistant. '
          'Answer the question using ONLY the provided context. '
          'If the answer is not in the context, say '
          '"I couldn\'t find that in the document."',
    );

    final userMessage = 'Context:\n$contextBlock\n\nQuestion: $question';

    await for (final chunk
        in session.create([LlamaTextContent(userMessage)])) {
      final text = chunk.choices.first.delta.content;
      if (text != null && text.isNotEmpty) {
        yield text;
      }
    }
  }

  Future<void> dispose() async {
    await _engine?.dispose();
    _engine = null;
  }
}