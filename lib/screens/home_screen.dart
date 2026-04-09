// lib/screens/home_screen.dart

import 'dart:async';
import 'dart:ui' show FontFeature;
import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart'; // for compute()
import 'package:file_picker/file_picker.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import '../models/chat_message.dart';
import '../services/pdf_service.dart';
import '../services/chunker_service.dart';
import '../services/embedding_service.dart';
import '../services/vector_store.dart';
import '../services/llm_service.dart';

class HomeScreen extends StatefulWidget {
  final String modelPath;
  const HomeScreen({super.key, required this.modelPath});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  // ── Services ────────────────────────────────────────────────────────────
  final _pdfService = PdfService();
  final _chunker = ChunkerService();
  final _embeddingService = EmbeddingService();
  final _vectorStore = VectorStore();
  final _llmService = LlmService();

  // ── State ────────────────────────────────────────────────────────────────
  final List<ChatMessage> _messages = [];
  final _inputController = TextEditingController();
  final _scrollController = ScrollController();

  bool _modelLoading = true;
  bool _pdfLoading = false;
  bool _answering = false;
  String? _pdfName;
  String? _errorBanner;

  // Progress for the embedding phase (0.0 – 1.0, null = not indexing)
  double? _indexProgress;

  // ── Generation timer ─────────────────────────────────────────────────────
  final Stopwatch _genStopwatch = Stopwatch();
  Timer? _tickTimer;
  int _elapsedMs = 0;

  @override
  void initState() {
    super.initState();
    _initModel();
  }

  Future<void> _initModel() async {
    try {
      await _embeddingService.init();
      await _llmService.loadModel(widget.modelPath);
    } catch (e) {
      _showError('Failed to load model: $e');
    } finally {
      if (mounted) setState(() => _modelLoading = false);
    }
  }

  Future<void> _pickPdf() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['pdf'],
    );
    if (result == null || result.files.single.path == null) return;

    final path = result.files.single.path!;
    final name = result.files.single.name;

    setState(() {
      _pdfLoading = true;
      _indexProgress = 0;
      _pdfName = name;
      _errorBanner = null;
    });
    _vectorStore.clear();

    try {
      final text = await _pdfService.extractText(path);
      if (text.trim().isEmpty) throw Exception('No text found in PDF.');

      final chunks = _chunker.chunk(text);

      // ── Embed chunks one-by-one, yielding to the event loop between each ──
      for (int i = 0; i < chunks.length; i++) {
        await Future.microtask(() {});

        final embedding = await _embeddingService.embed(chunks[i]);
        _vectorStore.add(chunks[i], embedding);

        if (mounted) {
          setState(() => _indexProgress = (i + 1) / chunks.length);
        }
      }

      if (mounted) {
        setState(() {
          _messages.clear();
          _indexProgress = null;
        });
        _addSystemMessage(
            '📄 **$name** loaded — ${chunks.length} chunks indexed. Ask me anything about it!');
      }
    } catch (e) {
      _showError('PDF error: $e');
      setState(() {
        _pdfName = null;
        _indexProgress = null;
      });
    } finally {
      if (mounted) setState(() => _pdfLoading = false);
    }
  }

  Future<void> _sendMessage() async {
    final text = _inputController.text.trim();
    if (text.isEmpty || _answering || _vectorStore.isEmpty) return;

    _inputController.clear();

    // ── Start generation timer ──────────────────────────────────────────
    _genStopwatch.reset();
    _genStopwatch.start();
    _elapsedMs = 0;
    _tickTimer?.cancel();
    _tickTimer = Timer.periodic(const Duration(milliseconds: 100), (_) {
      if (mounted) setState(() => _elapsedMs = _genStopwatch.elapsedMilliseconds);
    });

    setState(() {
      _messages.add(ChatMessage(role: MessageRole.user, content: text));
      _answering = true;
    });
    _scrollToBottom();

    try {
      // 1. Embed question
      final qEmbedding = await _embeddingService.embed(text);

      // 2. Retrieve top-5 chunks
      final results = _vectorStore.search(qEmbedding, text, topK: 3);

      final chunks = results.map((r) => r.chunk).toList();

      final previews = chunks
          .map((c) => c.length > 120 ? '${c.substring(0, 120)}…' : c)
          .toList();

      // 3. Build streaming assistant message
      final assistantMsg = ChatMessage(
        role: MessageRole.assistant,
        content: '',
        sourcePreviews: previews,
        isStreaming: true,
      );
      setState(() => _messages.add(assistantMsg));

      final buffer = StringBuffer();
      DateTime _lastRender = DateTime.now();

      await for (final token in _llmService.chat(chunks, text)) {
        buffer.write(token);
        // Only re-render every 80 ms instead of on every token.
        // This alone cuts UI work by ~10× on a fast model.
        final now = DateTime.now();
        if (now.difference(_lastRender).inMilliseconds >= 80) {
          _lastRender = now;
          setState(() {
            _messages[_messages.length - 1] = assistantMsg.copyWith(
              content: buffer.toString(),
              isStreaming: true,
            );
          });
          _scrollToBottom();
        }
      }

      // ── Stop timer and stamp the final message ──────────────────────
      _genStopwatch.stop();
      _tickTimer?.cancel();
      final totalMs = _genStopwatch.elapsedMilliseconds;

      // Final update with complete text and isStreaming = false,
      // which triggers the switch from plain Text → MarkdownBody.
      setState(() {
        _messages[_messages.length - 1] = assistantMsg.copyWith(
          content: buffer.toString(),
          isStreaming: false,
          generationMs: totalMs,
        );
        _answering = false;
        _elapsedMs = 0;
      });
      _scrollToBottom();
    } catch (e) {
      _genStopwatch.stop();
      _tickTimer?.cancel();
      setState(() {
        _answering = false;
        _elapsedMs = 0;
      });
      _showError('Generation error: $e');
    }
  }

  void _addSystemMessage(String content) {
    setState(() {
      _messages.add(ChatMessage(role: MessageRole.assistant, content: content));
    });
  }

  void _showError(String msg) {
    if (mounted) setState(() => _errorBanner = msg);
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  void dispose() {
    _tickTimer?.cancel();
    _llmService.dispose();
    _embeddingService.dispose();
    _pdfService.dispose();
    _inputController.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  // ── Build ─────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0F172A),
      appBar: _buildAppBar(),
      body: _modelLoading
          ? const Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(color: Color(0xFF6366F1)),
                  SizedBox(height: 16),
                  Text('Loading model…',
                      style: TextStyle(color: Color(0xFF94A3B8))),
                ],
              ),
            )
          : Column(
              children: [
                if (_errorBanner != null) _buildErrorBanner(),
                if (_vectorStore.isEmpty && !_pdfLoading) _buildEmptyState(),
                if (_pdfLoading) _buildPdfLoading(),
                Expanded(child: _buildMessageList()),
                _buildInputBar(),
              ],
            ),
    );
  }

  AppBar _buildAppBar() {
    return AppBar(
      backgroundColor: const Color(0xFF1E293B),
      title: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Study Assistant',
              style: TextStyle(color: Colors.white, fontSize: 16)),
          if (_pdfName != null)
            Text(
              _pdfName!,
              style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 11),
              overflow: TextOverflow.ellipsis,
            ),
        ],
      ),
      actions: [
        IconButton(
          icon:
              const Icon(Icons.upload_file_rounded, color: Color(0xFF6366F1)),
          tooltip: 'Pick PDF',
          onPressed: (_pdfLoading || _modelLoading || _answering)
              ? null
              : _pickPdf,
        ),
      ],
    );
  }

  Widget _buildEmptyState() {
    return Expanded(
      child: Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.picture_as_pdf_rounded,
                size: 56, color: Color(0xFF334155)),
            const SizedBox(height: 12),
            const Text(
              'Upload a PDF to get started',
              style: TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w600,
                  fontSize: 16),
            ),
            const SizedBox(height: 6),
            const Text(
              'Tap the upload icon in the top-right corner.',
              style: TextStyle(color: Color(0xFF94A3B8), fontSize: 13),
            ),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              onPressed: _pickPdf,
              icon: const Icon(Icons.upload_file_rounded),
              label: const Text('Pick PDF'),
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF6366F1),
                foregroundColor: Colors.white,
                shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(10)),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildPdfLoading() {
    final progress = _indexProgress;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(
                      strokeWidth: 2, color: Color(0xFF6366F1))),
              const SizedBox(width: 12),
              Text(
                progress == null
                    ? 'Extracting text…'
                    : 'Indexing chunks… ${(progress * 100).toInt()}%',
                style:
                    const TextStyle(color: Color(0xFF94A3B8), fontSize: 13),
              ),
            ],
          ),
          if (progress != null) ...[
            const SizedBox(height: 8),
            ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: LinearProgressIndicator(
                value: progress,
                backgroundColor: const Color(0xFF1E293B),
                color: const Color(0xFF6366F1),
                minHeight: 4,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildErrorBanner() {
    return Container(
      color: const Color(0xFF7F1D1D),
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Row(
        children: [
          Expanded(
            child: Text(_errorBanner!,
                style: const TextStyle(color: Colors.white, fontSize: 13)),
          ),
          IconButton(
            icon: const Icon(Icons.close, color: Colors.white, size: 18),
            onPressed: () => setState(() => _errorBanner = null),
          ),
        ],
      ),
    );
  }

  Widget _buildMessageList() {
    if (_messages.isEmpty) return const SizedBox.shrink();
    return ListView.builder(
      controller: _scrollController,
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
      itemCount: _messages.length,
      itemBuilder: (_, i) => _MessageBubble(message: _messages[i]),
    );
  }

  Widget _buildInputBar() {
    final canSend =
        !_answering && !_modelLoading && !_pdfLoading && _vectorStore.isNotEmpty;

    return Container(
      color: const Color(0xFF1E293B),
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 16),
      child: Row(
        children: [
          Expanded(
            child: TextField(
              controller: _inputController,
              enabled: canSend,
              style: const TextStyle(color: Colors.white),
              decoration: InputDecoration(
                hintText: _vectorStore.isEmpty
                    ? 'Upload a PDF first…'
                    : 'Ask a question…',
                hintStyle: const TextStyle(color: Color(0xFF475569)),
                filled: true,
                fillColor: const Color(0xFF0F172A),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide.none,
                ),
                contentPadding:
                    const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              ),
              onSubmitted: canSend ? (_) => _sendMessage() : null,
              textInputAction: TextInputAction.send,
            ),
          ),
          const SizedBox(width: 8),
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 200),
            child: _answering
                ? Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 12),
                    child: _LiveTimer(elapsedMs: _elapsedMs),
                  )
                : IconButton(
                    onPressed: canSend ? _sendMessage : null,
                    icon: const Icon(Icons.send_rounded),
                    color: canSend
                        ? const Color(0xFF6366F1)
                        : const Color(0xFF334155),
                  ),
          ),
        ],
      ),
    );
  }
}

// ── Live Timer Widget ─────────────────────────────────────────────────────────

/// Displays a running mm:ss.t timer while the model is generating.
class _LiveTimer extends StatelessWidget {
  final int elapsedMs;
  const _LiveTimer({required this.elapsedMs});

  String _format(int ms) {
    final s = ms ~/ 1000;
    final m = s ~/ 60;
    final tenths = (ms % 1000) ~/ 100;
    return '${m.toString().padLeft(2, '0')}:${(s % 60).toString().padLeft(2, '0')}.${tenths}';
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        const SizedBox(
          width: 14,
          height: 14,
          child: CircularProgressIndicator(
            strokeWidth: 1.5,
            color: Color(0xFF6366F1),
          ),
        ),
        const SizedBox(width: 8),
        Text(
          _format(elapsedMs),
          style: const TextStyle(
            color: Color(0xFF6366F1),
            fontSize: 13,
            fontFeatures: [FontFeature.tabularFigures()],
            fontWeight: FontWeight.w600,
          ),
        ),
      ],
    );
  }
}

// ── Message Bubble ────────────────────────────────────────────────────────────

class _MessageBubble extends StatefulWidget {
  final ChatMessage message;
  const _MessageBubble({required this.message});

  @override
  State<_MessageBubble> createState() => _MessageBubbleState();
}

class _MessageBubbleState extends State<_MessageBubble> {
  bool _showSources = false;

  /// Renders content with appropriate widget.
  /// • While streaming → plain Text (zero parse cost, cursor blink)
  /// • After streaming  → MarkdownBody (headers, bold, lists, code blocks)
  Widget _renderContent(String content, bool isStreaming) {
    if (content.isEmpty && isStreaming) {
      return const Text('▌', style: TextStyle(color: Colors.white, fontSize: 14));
    }

    // During streaming use a plain Text widget — it's O(n) not O(n²) and
    // avoids re-parsing the growing markdown string on every token tick.
    if (isStreaming) {
      return Text(
        content,
        style: const TextStyle(color: Colors.white, fontSize: 14, height: 1.5),
      );
    }

    // Streaming complete → render full markdown.
    return MarkdownBody(
      data: content,
      selectable: true,
      styleSheet: MarkdownStyleSheet(
        p: const TextStyle(color: Colors.white, fontSize: 14, height: 1.5),
        h1: const TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.bold),
        h2: const TextStyle(color: Colors.white, fontSize: 17, fontWeight: FontWeight.bold),
        h3: const TextStyle(color: Colors.white, fontSize: 15, fontWeight: FontWeight.w600),
        strong: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold),
        em: const TextStyle(color: Color(0xFFE2E8F0), fontStyle: FontStyle.italic),
        code: const TextStyle(
            color: Color(0xFF7DD3FC),
            backgroundColor: Color(0xFF0F172A),
            fontSize: 13),
        codeblockDecoration: BoxDecoration(
          color: const Color(0xFF0F172A),
          borderRadius: BorderRadius.circular(8),
        ),
        listBullet: const TextStyle(color: Color(0xFF6366F1), fontSize: 14),
        blockquote: const TextStyle(color: Color(0xFF94A3B8), fontSize: 14),
        horizontalRuleDecoration: const BoxDecoration(
          border: Border(top: BorderSide(color: Color(0xFF334155))),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isUser = widget.message.role == MessageRole.user;

    return Padding(
      padding: EdgeInsets.only(
        top: 6,
        bottom: 6,
        left: isUser ? 48 : 0,
        right: isUser ? 0 : 48,
      ),
      child: Column(
        crossAxisAlignment:
            isUser ? CrossAxisAlignment.end : CrossAxisAlignment.start,
        children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
            decoration: BoxDecoration(
              color:
                  isUser ? const Color(0xFF6366F1) : const Color(0xFF1E293B),
              borderRadius: BorderRadius.circular(14),
            ),
            child: isUser
                ? Text(
                    widget.message.content,
                    style: const TextStyle(color: Colors.white, fontSize: 14),
                  )
                : Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      _renderContent(
                        widget.message.content,
                        widget.message.isStreaming,
                      ),
                      if (widget.message.isStreaming) ...[
                        const SizedBox(height: 6),
                        const SizedBox(
                          width: 14,
                          height: 14,
                          child: CircularProgressIndicator(
                              strokeWidth: 1.5, color: Color(0xFF6366F1)),
                        ),
                      ],
                      if (!widget.message.isStreaming &&
                          widget.message.generationMs != null) ...[
                        const SizedBox(height: 8),
                        _GenerationTimeBadge(ms: widget.message.generationMs!),
                      ],
                    ],
                  ),
          ),
          if (!isUser && widget.message.sourcePreviews.isNotEmpty) ...[
            const SizedBox(height: 4),
            GestureDetector(
              onTap: () => setState(() => _showSources = !_showSources),
              child: Text(
                _showSources
                    ? '▲ Hide sources'
                    : '▼ Show sources (${widget.message.sourcePreviews.length})',
                style: const TextStyle(color: Color(0xFF6366F1), fontSize: 12),
              ),
            ),
            if (_showSources) ...[
              const SizedBox(height: 6),
              ...widget.message.sourcePreviews.asMap().entries.map(
                    (e) => Container(
                      margin: const EdgeInsets.only(bottom: 4),
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0F172A),
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(color: const Color(0xFF334155)),
                      ),
                      child: Text(
                        '[${e.key + 1}] ${e.value}',
                        style: const TextStyle(
                            color: Color(0xFF94A3B8),
                            fontSize: 12,
                            height: 1.4),
                      ),
                    ),
                  ),
            ],
          ],
        ],
      ),
    );
  }
}

extension on VectorStore {
  bool get isNotEmpty => !isEmpty;
}

// ── Generation Time Badge ─────────────────────────────────────────────────────

class _GenerationTimeBadge extends StatelessWidget {
  final int ms;
  const _GenerationTimeBadge({required this.ms});

  String _format(int ms) {
    if (ms < 1000) return '${ms}ms';
    final s = ms / 1000.0;
    return '${s.toStringAsFixed(1)}s';
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        const Icon(Icons.timer_outlined, size: 11, color: Color(0xFF475569)),
        const SizedBox(width: 4),
        Text(
          'Generated in ${_format(ms)}',
          style: const TextStyle(
            color: Color(0xFF475569),
            fontSize: 11,
            fontFeatures: [FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }
}