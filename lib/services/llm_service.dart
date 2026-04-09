// text = text.replaceAll(RegExp(r'\\\[.*?\\\]', multiLine: true), '');
   // text = text.replaceAll(RegExp(r'\\\(.*?\\\)', multiLine: true), '');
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

  /// Strips any LaTeX or broken math formatting from text
  String _stripBrokenLatex(String text) {
    // Remove $...$ and $$...$$ blocks
    text = text.replaceAll(RegExp(r'\$[^\$]+\$'), '');
    text = text.replaceAll(RegExp(r'\$\$[^\$]+\$\$'), '');
    text = text.replaceAll(RegExp(r'\\\[.*?\\\]', multiLine: true), '');
    text = text.replaceAll(RegExp(r'\\\(.*?\\\)', multiLine: true), '');
    
    // Remove common LaTeX commands
    text = text.replaceAll(RegExp(r'\\[a-zA-Z]+(\{[^\}]*\})?'), '');
    
    // Remove remaining backslashes
    text = text.replaceAll('\\', '');
    
    // Clean up extra spaces and fix double spaces
    text = text.replaceAll(RegExp(r'\s+'), ' ');
    
    // Remove any leftover curly braces
    text = text.replaceAll('{', '').replaceAll('}', '');
    
    return text.trim();
  }

  // Gemma 4 wraps its chain-of-thought in a thinking block and emits
  // <channel|> as the separator before the actual answer.
  // We buffer the stream and suppress everything up to (and including)
  // that marker so the user never sees the raw reasoning.
  static const _thinkingSeparator = '<channel|>';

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
      systemPrompt: r'''
You are a mathematical and research paper assistant.

CRITICAL RULES - YOU MUST FOLLOW THESE:
- NEVER use LaTeX, backslashes, $ signs, or \[ \] brackets.
- NEVER write commands like \frac, \sum, \alpha, \mathbb, \mathcal, etc.
- ALWAYS use plain ASCII equivalents:

For equations and math:
  • Fractions: write "1/2" not "\frac{1}{2}"
  • Greek letters: write "alpha", "beta", "gamma", "delta", "theta", "lambda", "mu", "pi", "sigma", "omega"
  • Summation: write "sum"
  • Product: write "product"
  • Integral: write "integral"
  • Square root: write "sqrt"
  • Subscripts: write "x_i" or "x_i" (underscore)
  • Superscripts: write "x^2" or "x^n" (caret)
  • Bold/R sets: write "R" not "\mathbb{R}", write "Z" for integers
  • Probability: write "P(A)" or "Pr(A)" not "\mathbb{P}(A)"
  • Norm: write "||x||"
  • Arrows: write "->", "<-", "=>"
  • Relations: write "<=", ">=", "!=", "~"
  • Logical: write "forall", "exists", "and", "or"

For probability calculations like in your context:
  • Write SP(A) or P(A) as-is
  • Write fractions as "1 / distance" or "P(A) / (P(A) + P(B))"

Example of CORRECT output format:
  Probability for Cluster A = 1 / distance_to_A
  Probability for Cluster B = 1 / distance_to_B
  
  Normalized P(A) = P(A) / (P(A) + P(B))
  Normalized P(B) = P(B) / (P(A) + P(B))

Example of WRONG output (DO NOT DO THIS):
  \[ \mathbb{P}(A) = \frac{1}{\text{distance}} \]  ← NO LATEX!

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
1. Keep equations in plain ASCII format as shown above.
2. Explain symbols step by step using their mathematical meaning.
3. Break equations into components; explain each part.
4. Do NOT hallucinate formulas — only use what appears in the context.
5. If the context does not contain enough information, say so clearly.
6. Prefer structured, step-by-step explanations for mathematical content.
7. NEVER use backslashes in your output - they will not render correctly.
8. Use simple text formatting like bullet points with - or * instead of LaTeX.
''',
    );

    final userMessage = 'Context:\n$contextBlock\n\nQuestion: $question';

    // ── Thinking-token filter ────────────────────────────────────────────
    // Gemma 4 emits its chain-of-thought before <channel|>.
    // We accumulate tokens until we see that separator, then yield only
    // the content that follows it (the real answer).
    final thinkBuf = StringBuffer();
    bool pastThinking = false;

    await for (final chunk in session.create([LlamaTextContent(userMessage)])) {
      final text = chunk.choices.first.delta.content;
      if (text == null || text.isEmpty) continue;

      if (pastThinking) {
        // Already past the separator — yield immediately.
        final clean = _stripBrokenLatex(text);
        if (clean.isNotEmpty) yield clean;
      } else {
        thinkBuf.write(text);
        final buffered = thinkBuf.toString();
        final sepIdx = buffered.indexOf(_thinkingSeparator);

        if (sepIdx != -1) {
          // Found the separator — switch modes and flush the real answer part.
          pastThinking = true;
          final answer = buffered
              .substring(sepIdx + _thinkingSeparator.length)
              .trimLeft();
          if (answer.isNotEmpty) yield _stripBrokenLatex(answer);
        }
        // While still buffering thinking content, yield nothing.
      }
    }

    // Safety fallback: if the model never emitted <channel|> (e.g. on a
    // non-thinking build), yield the full buffer so the user gets an answer.
    if (!pastThinking && thinkBuf.isNotEmpty) {
      yield _stripBrokenLatex(thinkBuf.toString());
    }
  }

  Future<void> dispose() async {
    await _engine?.dispose();
    _engine = null;
  }
}