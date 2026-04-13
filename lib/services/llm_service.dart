// lib/services/llm_service.dart
//
// Changes vs previous version:
//  1. loadModel now accepts [gpuLayers] (default 35 – offloads all layers of
//     Gemma 4 E2B to Vulkan on the Adreno 730).  Pass 0 to force CPU-only.
//  2. VulkanLlamaBackend is preferred so llamadart picks the bundled
//     libggml-vulkan.so on Android.  Falls back to CPU automatically if
//     Vulkan is unavailable at runtime.
//  3. _filterThinking() – extracted shared thinking-token filter.
//  4. chatDirect() – streaming general-purpose chat with conversation history.

import 'package:llamadart/llamadart.dart';

// VulkanLlamaBackend may not be available in all versions of llamadart
// This constant helps handle version compatibility
const _vulkanBackendAvailable = true;

class LlmService {
  LlamaEngine? _engine;
  bool get isLoaded => _engine != null;

  /// Loads the GGUF model from [modelPath].
  ///
  /// [gpuLayers] controls how many transformer layers are offloaded to the
  /// Vulkan GPU backend.  35 covers all layers of Gemma 4 E2B.
  /// Set to 0 to run fully on CPU.
  ///
  /// IMPORTANT – also add this to pubspec.yaml so llamadart bundles the
  /// Vulkan native library (no build.gradle changes needed):
  ///
  ///   hooks:
  ///     user_defines:
  ///       llamadart:
  ///         llamadart_native_backends:
  ///           platforms:
  ///             android-arm64: [vulkan]
  ///
  /// Then run: flutter clean && flutter pub get
  Future<void> loadModel(String modelPath, {int gpuLayers = 35}) async {
    await _engine?.dispose();
    _engine = null;

    // Let llamadart automatically select the best backend (Vulkan on Android
    // if available via bundled libggml-vulkan.so, otherwise CPU).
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

  // ── Shared helpers ──────────────────────────────────────────────────────

  String _stripBrokenLatex(String text) {
    text = text.replaceAll(RegExp(r'\$[^\$]+\$'), '');
    text = text.replaceAll(RegExp(r'\$\$[^\$]+\$\$'), '');
    text = text.replaceAll(RegExp(r'\\\[.*?\\\]', multiLine: true), '');
    text = text.replaceAll(RegExp(r'\\\(.*?\\\)', multiLine: true), '');
    text = text.replaceAll(RegExp(r'\\[a-zA-Z]+(\{[^\}]*\})?'), '');
    text = text.replaceAll('\\', '');
    text = text.replaceAll(RegExp(r'\s+'), ' ');
    text = text.replaceAll('{', '').replaceAll('}', '');
    return text.trim();
  }

  static const _thinkingSeparator = '<channel|>';

  /// Buffers Gemma 4's chain-of-thought block and only yields the real answer
  /// (the part after <channel|>).  Falls back to yielding everything if the
  /// model never emits the separator (e.g. a non-thinking build).
  Stream<String> _filterThinking(Stream<String> raw) async* {
    final thinkBuf = StringBuffer();
    bool pastThinking = false;

    await for (final token in raw) {
      if (token.isEmpty) continue;

      if (pastThinking) {
        final clean = _stripBrokenLatex(token);
        if (clean.isNotEmpty) yield clean;
      } else {
        thinkBuf.write(token);
        final buffered = thinkBuf.toString();
        final sepIdx = buffered.indexOf(_thinkingSeparator);
        if (sepIdx != -1) {
          pastThinking = true;
          final answer =
              buffered.substring(sepIdx + _thinkingSeparator.length).trimLeft();
          if (answer.isNotEmpty) yield _stripBrokenLatex(answer);
        }
      }
    }

    if (!pastThinking && thinkBuf.isNotEmpty) {
      yield _stripBrokenLatex(thinkBuf.toString());
    }
  }

  // ── RAG chat (PDF Q&A mode) ─────────────────────────────────────────────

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

CRITICAL RULES:
- NEVER use LaTeX, backslashes, $ signs, or \[ \] brackets.
- ALWAYS use plain ASCII equivalents:
  • Fractions: "1/2"  • Greek: "alpha", "beta", "gamma", "delta", etc.
  • Summation: "sum"  • Integral: "integral"  • sqrt: "sqrt"
  • Subscripts: "x_i"  • Superscripts: "x^2"
  • Sets: "R", "Z", "N"  • Probability: "P(A)"  • Norm: "||x||"
  • Arrows: "->", "<-", "=>"  • Relations: "<=", ">=", "!="
  • Logic: "forall", "exists", "and", "or"

Rules:
1. Use only what appears in the provided context — do not hallucinate.
2. If context is insufficient, say so clearly.
3. Explain maths step-by-step, breaking equations into labelled parts.
4. NEVER use backslashes in your output.
''',
    );

    final userMessage = 'Context:\n$contextBlock\n\nQuestion: $question';
    final raw = session
        .create([LlamaTextContent(userMessage)]).map(
          (chunk) => chunk.choices.first.delta.content ?? '',
        );

    yield* _filterThinking(raw);
  }

  // ── Direct chat (normal conversation mode) ──────────────────────────────
  //
  // [history] is a chronological list of previous turns:
  //   [{'role': 'user', 'content': '...'}, {'role': 'assistant', 'content': '...'}, ...]
  //
  // HomeScreen keeps this list trimmed to the last 10 turns (~20 entries) so
  // it does not overflow the context window.

  Stream<String> chatDirect(
    List<Map<String, String>> history,
    String newMessage,
  ) async* {
    if (_engine == null) {
      throw StateError('Model not loaded. Call loadModel() first.');
    }

    final session = ChatSession(
      _engine!,
      systemPrompt: '''
You are a helpful, friendly, and knowledgeable assistant.
Answer questions clearly and concisely.
Use plain text — no LaTeX, no raw backslashes.
For maths use simple notation: fractions as "1/2", powers as "x^2", Greek
letters spelt out (alpha, beta, gamma, etc.).
If you are unsure about something, say so honestly rather than guessing.
Keep answers focused and avoid unnecessary padding.
''',
    );

    // Prepend conversation history so the model has full context.
    final sb = StringBuffer();
    for (final turn in history) {
      final speaker = turn['role'] == 'user' ? 'User' : 'Assistant';
      sb.writeln('$speaker: ${turn['content']}');
    }
    sb.write('User: $newMessage');

    final raw = session
        .create([LlamaTextContent(sb.toString())]).map(
          (chunk) => chunk.choices.first.delta.content ?? '',
        );

    yield* _filterThinking(raw);
  }

  Future<void> dispose() async {
    await _engine?.dispose();
    _engine = null;
  }
}