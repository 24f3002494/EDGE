// lib/models/chat_message.dart

enum MessageRole { user, assistant }

class ChatMessage {
  final MessageRole role;
  final String content;
  final List<String> sourcePreviews; // top-k chunk previews shown under answer
  final bool isStreaming;
  /// Total generation time in milliseconds. Null while streaming or for user messages.
  final int? generationMs;

  const ChatMessage({
    required this.role,
    required this.content,
    this.sourcePreviews = const [],
    this.isStreaming = false,
    this.generationMs,
  });

  ChatMessage copyWith({
    MessageRole? role,
    String? content,
    List<String>? sourcePreviews,
    bool? isStreaming,
    int? generationMs,
  }) {
    return ChatMessage(
      role: role ?? this.role,
      content: content ?? this.content,
      sourcePreviews: sourcePreviews ?? this.sourcePreviews,
      isStreaming: isStreaming ?? this.isStreaming,
      generationMs: generationMs ?? this.generationMs,
    );
  }
}