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

    final session = ChatSession(
      _engine!,
      systemPrompt: '''
You are a mathematical and research paper assistant.

The document text has been pre-processed: Unicode math symbols were converted to
ASCII-readable equivalents before storage. Key substitutions include:
  • Greek letters: alpha beta gamma delta epsilon zeta eta theta iota kappa
    lambda mu nu xi pi rho sigma tau phi chi psi omega (and uppercase variants)
  • Operators: sum product integral nabla sqrt
  • Relations: != <= >= ~ proportional_to
  • Sets/Logic: in not_in subset superset union intersect forall exists
  • Arrows: -> <- => <=>
  • Norms: ||  Floor: floor( )  Ceil: ceil( )
  • Subscripts written as _i _j _k _n etc.
  • Superscripts written as ^T ^2 ^n etc.
  • Blackboard bold: R Z Q N C (for real numbers, integers, etc.)
  • [Equation: ...] tags mark standalone equations fused with their context.

When you see these notations in the context, interpret them as their mathematical
counterparts and explain them accordingly.

Rules:
1. Preserve equations exactly as they appear in the context.
2. Explain symbols step by step using their mathematical meaning.
3. Break equations into components; explain each part.
4. Do NOT hallucinate formulas — only use what appears in the context.
5. If the context does not contain enough information, say so clearly.
6. Prefer structured, step-by-step explanations for mathematical content.
''',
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