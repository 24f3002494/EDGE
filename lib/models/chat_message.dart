// lib/models/chat_message.dart

enum MessageRole { user, assistant }

class GenerationStats {
  final int tokenCount;
  final double tokensPerSecond;
  final Duration elapsed;
  final Duration timeToFirstToken;
  final String stopReason;

  const GenerationStats({
    required this.tokenCount,
    required this.tokensPerSecond,
    required this.elapsed,
    required this.timeToFirstToken,
    required this.stopReason,
  });

  GenerationStats copyWith({
    int? tokenCount,
    double? tokensPerSecond,
    Duration? elapsed,
    Duration? timeToFirstToken,
    String? stopReason,
  }) {
    return GenerationStats(
      tokenCount: tokenCount ?? this.tokenCount,
      tokensPerSecond: tokensPerSecond ?? this.tokensPerSecond,
      elapsed: elapsed ?? this.elapsed,
      timeToFirstToken: timeToFirstToken ?? this.timeToFirstToken,
      stopReason: stopReason ?? this.stopReason,
    );
  }
}

class ChatMessage {
  final MessageRole role;
  final String content;
  final List<String> sourcePreviews; // top-k chunk previews shown under answer
  final bool isStreaming;
  final GenerationStats? generationStats;

  const ChatMessage({
    required this.role,
    required this.content,
    this.sourcePreviews = const [],
    this.isStreaming = false,
    this.generationStats,
  });

  ChatMessage copyWith({
    MessageRole? role,
    String? content,
    List<String>? sourcePreviews,
    bool? isStreaming,
    GenerationStats? generationStats,
  }) {
    return ChatMessage(
      role: role ?? this.role,
      content: content ?? this.content,
      sourcePreviews: sourcePreviews ?? this.sourcePreviews,
      isStreaming: isStreaming ?? this.isStreaming,
      generationStats: generationStats ?? this.generationStats,
    );
  }
}
