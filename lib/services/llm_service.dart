// lib/services/llm_service.dart

import 'package:llamadart/llamadart.dart';

class LlmStreamChunk {
  final String text;
  final String? stopReason;
  final int? completionTokens;

  const LlmStreamChunk({
    required this.text,
    this.stopReason,
    this.completionTokens,
  });
}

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
  Stream<LlmStreamChunk> chat(List<String> contextChunks, String question) async* {
    if (_engine == null) {
      throw StateError('Model not loaded. Call loadModel() first.');
    }

    final contextBlock = contextChunks
        .asMap()
        .entries
        .map((e) => '[${e.key + 1}] ${e.value.trim()}')
        .join('\n\n');

    final session = ChatSession(
      _engine!,
      systemPrompt: '''
You are a study assistant for technical PDFs.
Use only the provided context.
If the answer is missing, say: "I couldn't find that in the document."
Explain math clearly and step by step.
Keep equations exactly as they appear in context.
Do not invent formulas or facts.
''',
    );

    final userMessage = 'Context:\n$contextBlock\n\nQuestion: $question';

    await for (final chunk in session.create([LlamaTextContent(userMessage)])) {
      final choice = chunk.choices.first;
      final text = choice.delta.content ?? '';
      final stopReason = _extractStopReason(choice);
      final completionTokens = _extractCompletionTokens(chunk);

      if (text.isNotEmpty || stopReason != null || completionTokens != null) {
        yield LlmStreamChunk(
          text: text,
          stopReason: stopReason,
          completionTokens: completionTokens,
        );
      }
    }
  }

  String? _extractStopReason(Object choice) {
    try {
      final dynamic dynamicChoice = choice;
      final dynamic reason = dynamicChoice.finishReason ??
          dynamicChoice.finish_reason ??
          dynamicChoice.stopReason ??
          dynamicChoice.stop_reason;

      if (reason == null) return null;
      final text = reason.toString().trim();
      return text.isEmpty ? null : text;
    } catch (_) {
      return null;
    }
  }

  int? _extractCompletionTokens(Object chunk) {
    try {
      final dynamic dynamicChunk = chunk;
      final dynamic usage = dynamicChunk.usage;
      if (usage == null) return null;

      final dynamic tokenValue = usage.completionTokens ??
          usage.completion_tokens ??
          usage.outputTokens ??
          usage.output_tokens;

      if (tokenValue is int) return tokenValue;
      if (tokenValue is num) return tokenValue.toInt();
      if (tokenValue != null) return int.tryParse(tokenValue.toString());
      return null;
    } catch (_) {
      return null;
    }
  }

  Future<void> dispose() async {
    await _engine?.dispose();
    _engine = null;
  }
}