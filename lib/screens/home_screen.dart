// lib/screens/home_screen.dart

import 'dart:async';
import 'dart:ui' show FontFeature;
import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import '../models/chat_message.dart';
import '../services/pdf_service.dart';
import '../services/chunker_service.dart';
import '../services/embedding_service.dart';
import '../services/vector_store.dart';
import '../services/llm_service.dart';

// ── App mode ──────────────────────────────────────────────────────────────────

enum _AppMode { chat, pdf }

// ── HomeScreen ────────────────────────────────────────────────────────────────

class HomeScreen extends StatefulWidget {
  final String modelPath;
  const HomeScreen({super.key, required this.modelPath});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  // ── Services ─────────────────────────────────────────────────────────────
  final _pdfService      = PdfService();
  final _chunker         = ChunkerService();
  final _embeddingService = EmbeddingService();
  final _vectorStore     = VectorStore();
  final _llmService      = LlmService();

  // ── Shared UI ─────────────────────────────────────────────────────────────
  final _inputController  = TextEditingController();
  bool  _modelLoading     = true;
  bool  _answering        = false;   // true while either mode is generating
  String? _errorBanner;

  // ── Mode ──────────────────────────────────────────────────────────────────
  _AppMode _currentMode = _AppMode.chat;

  // ── Chat mode state ───────────────────────────────────────────────────────
  final List<ChatMessage>       _chatMessages = [];
  final ScrollController        _chatScroll   = ScrollController();
  /// Trimmed conversation history sent to the LLM for context (max 10 turns).
  final List<Map<String,String>> _chatHistory  = [];

  // ── PDF Q&A mode state ────────────────────────────────────────────────────
  final List<ChatMessage> _pdfMessages = [];
  final ScrollController  _pdfScroll   = ScrollController();
  bool    _pdfLoading   = false;
  String? _pdfName;
  double? _indexProgress;

  // ── Generation timer ──────────────────────────────────────────────────────
  final Stopwatch _genStopwatch = Stopwatch();
  Timer?  _tickTimer;
  int     _elapsedMs = 0;

  // ── Init / dispose ────────────────────────────────────────────────────────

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

  @override
  void dispose() {
    _tickTimer?.cancel();
    _llmService.dispose();
    _embeddingService.dispose();
    _pdfService.dispose();
    _inputController.dispose();
    _chatScroll.dispose();
    _pdfScroll.dispose();
    super.dispose();
  }

  // ── Timer helpers ─────────────────────────────────────────────────────────

  void _startTimer() {
    _genStopwatch.reset();
    _genStopwatch.start();
    _elapsedMs = 0;
    _tickTimer?.cancel();
    _tickTimer = Timer.periodic(const Duration(milliseconds: 100), (_) {
      if (mounted) setState(() => _elapsedMs = _genStopwatch.elapsedMilliseconds);
    });
  }

  int _stopTimer() {
    _genStopwatch.stop();
    _tickTimer?.cancel();
    return _genStopwatch.elapsedMilliseconds;
  }

  // ── Chat mode – send message ──────────────────────────────────────────────

  Future<void> _sendChatMessage() async {
    final text = _inputController.text.trim();
    if (text.isEmpty || _answering) return;

    _inputController.clear();
    _startTimer();

    setState(() {
      _chatMessages.add(ChatMessage(role: MessageRole.user, content: text));
      _answering = true;
    });
    _scrollTo(_chatScroll);

    try {
      final assistantMsg = ChatMessage(
        role: MessageRole.assistant,
        content: '',
        isStreaming: true,
      );
      setState(() => _chatMessages.add(assistantMsg));

      final buffer   = StringBuffer();
      var   lastRender = DateTime.now();

      await for (final token in _llmService.chatDirect(_chatHistory, text)) {
        buffer.write(token);
        final now = DateTime.now();
        if (now.difference(lastRender).inMilliseconds >= 80) {
          lastRender = now;
          setState(() {
            _chatMessages[_chatMessages.length - 1] =
                assistantMsg.copyWith(content: buffer.toString(), isStreaming: true);
          });
          _scrollTo(_chatScroll);
        }
      }

      final totalMs  = _stopTimer();
      final response = buffer.toString();

      // Append to history and keep it bounded to 10 turns (20 entries).
      _chatHistory
        ..add({'role': 'user',      'content': text})
        ..add({'role': 'assistant', 'content': response});
      if (_chatHistory.length > 20) _chatHistory.removeRange(0, 2);

      setState(() {
        _chatMessages[_chatMessages.length - 1] = assistantMsg.copyWith(
          content:      response,
          isStreaming:  false,
          generationMs: totalMs,
        );
        _answering = false;
        _elapsedMs = 0;
      });
      _scrollTo(_chatScroll);
    } catch (e) {
      _stopTimer();
      setState(() { _answering = false; _elapsedMs = 0; });
      _showError('Generation error: $e');
    }
  }

  // ── PDF Q&A mode – pick & index PDF ──────────────────────────────────────

  Future<void> _pickPdf() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['pdf'],
    );
    if (result == null || result.files.single.path == null) return;

    final path = result.files.single.path!;
    final name = result.files.single.name;

    setState(() {
      _pdfLoading    = true;
      _indexProgress = 0;
      _pdfName       = name;
      _errorBanner   = null;
    });
    _vectorStore.clear();

    try {
      final text = await _pdfService.extractText(path);
      if (text.trim().isEmpty) throw Exception('No text found in PDF.');

      final chunks = _chunker.chunk(text);

      for (int i = 0; i < chunks.length; i++) {
        await Future.microtask(() {});
        final embedding = await _embeddingService.embed(chunks[i]);
        _vectorStore.add(chunks[i], embedding);
        if (mounted) setState(() => _indexProgress = (i + 1) / chunks.length);
      }

      if (mounted) {
        setState(() {
          _pdfMessages.clear();
          _indexProgress = null;
        });
        _addPdfSystemMessage(
          '📄 **$name** loaded — ${chunks.length} chunks indexed. Ask me anything about it!',
        );
      }
    } catch (e) {
      _showError('PDF error: $e');
      setState(() { _pdfName = null; _indexProgress = null; });
    } finally {
      if (mounted) setState(() => _pdfLoading = false);
    }
  }

  // ── PDF Q&A mode – send question ──────────────────────────────────────────

  Future<void> _sendPdfMessage() async {
    final text = _inputController.text.trim();
    if (text.isEmpty || _answering || _vectorStore.isEmpty) return;

    _inputController.clear();
    _startTimer();

    setState(() {
      _pdfMessages.add(ChatMessage(role: MessageRole.user, content: text));
      _answering = true;
    });
    _scrollTo(_pdfScroll);

    try {
      final qEmbedding = await _embeddingService.embed(text);
      final results    = _vectorStore.search(qEmbedding, text, topK: 3);
      final chunks     = results.map((r) => r.chunk).toList();
      final previews   = chunks
          .map((c) => c.length > 120 ? '${c.substring(0, 120)}…' : c)
          .toList();

      final assistantMsg = ChatMessage(
        role: MessageRole.assistant,
        content: '',
        sourcePreviews: previews,
        isStreaming: true,
      );
      setState(() => _pdfMessages.add(assistantMsg));

      final buffer   = StringBuffer();
      var   lastRender = DateTime.now();

      await for (final token in _llmService.chat(chunks, text)) {
        buffer.write(token);
        final now = DateTime.now();
        if (now.difference(lastRender).inMilliseconds >= 80) {
          lastRender = now;
          setState(() {
            _pdfMessages[_pdfMessages.length - 1] =
                assistantMsg.copyWith(content: buffer.toString(), isStreaming: true);
          });
          _scrollTo(_pdfScroll);
        }
      }

      final totalMs = _stopTimer();

      setState(() {
        _pdfMessages[_pdfMessages.length - 1] = assistantMsg.copyWith(
          content:      buffer.toString(),
          isStreaming:  false,
          generationMs: totalMs,
        );
        _answering = false;
        _elapsedMs = 0;
      });
      _scrollTo(_pdfScroll);
    } catch (e) {
      _stopTimer();
      setState(() { _answering = false; _elapsedMs = 0; });
      _showError('Generation error: $e');
    }
  }

  // ── Shared helpers ────────────────────────────────────────────────────────

  void _addPdfSystemMessage(String content) {
    setState(() {
      _pdfMessages.add(ChatMessage(role: MessageRole.assistant, content: content));
    });
  }

  void _showError(String msg) {
    if (mounted) setState(() => _errorBanner = msg);
  }

  void _scrollTo(ScrollController controller) {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (controller.hasClients) {
        controller.animateTo(
          controller.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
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
                _buildModeToggle(),
                if (_errorBanner != null) _buildErrorBanner(),
                if (_currentMode == _AppMode.pdf) ...[
                  if (_pdfLoading)  _buildPdfLoading()
                  else if (_vectorStore.isEmpty) _buildPdfEmptyState(),
                ],
                if (_currentMode == _AppMode.chat && _chatMessages.isEmpty)
                  _buildChatEmptyState(),
                Expanded(child: _buildMessageList()),
                _buildInputBar(),
              ],
            ),
    );
  }

  // ── App bar ───────────────────────────────────────────────────────────────

  PreferredSizeWidget _buildAppBar() {
    return AppBar(
      backgroundColor: const Color(0xFF1E293B),
      elevation: 0,
      title: Row(
        children: [
          const Icon(Icons.school_rounded, color: Color(0xFF6366F1), size: 22),
          const SizedBox(width: 8),
          const Text('Study Assistant',
              style: TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w600,
                  fontSize: 17)),
        ],
      ),
      actions: [
        if (_currentMode == _AppMode.pdf)
          IconButton(
            icon: const Icon(Icons.upload_file_rounded, color: Color(0xFF94A3B8)),
            tooltip: 'Upload PDF',
            onPressed: (_pdfLoading || _answering) ? null : _pickPdf,
          ),
        if (_currentMode == _AppMode.chat && _chatMessages.isNotEmpty)
          IconButton(
            icon: const Icon(Icons.delete_outline_rounded,
                color: Color(0xFF94A3B8)),
            tooltip: 'Clear conversation',
            onPressed: _answering
                ? null
                : () => setState(() {
                      _chatMessages.clear();
                      _chatHistory.clear();
                    }),
          ),
        const SizedBox(width: 4),
      ],
    );
  }

  // ── Mode toggle ───────────────────────────────────────────────────────────

  Widget _buildModeToggle() {
    return Container(
      color: const Color(0xFF1E293B),
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
      child: Row(
        children: [
          _ModeTab(
            label: 'Chat',
            icon: Icons.chat_bubble_outline_rounded,
            selected: _currentMode == _AppMode.chat,
            onTap: _answering
                ? null
                : () => setState(() => _currentMode = _AppMode.chat),
          ),
          const SizedBox(width: 8),
          _ModeTab(
            label: 'PDF Q&A',
            icon: Icons.picture_as_pdf_outlined,
            selected: _currentMode == _AppMode.pdf,
            onTap: _answering
                ? null
                : () => setState(() => _currentMode = _AppMode.pdf),
          ),
        ],
      ),
    );
  }

  // ── Empty states ──────────────────────────────────────────────────────────

  Widget _buildChatEmptyState() {
    return Expanded(
      child: Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 32),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: const Color(0xFF6366F1).withOpacity(0.1),
                  shape: BoxShape.circle,
                ),
                child: const Icon(Icons.chat_bubble_rounded,
                    color: Color(0xFF6366F1), size: 40),
              ),
              const SizedBox(height: 20),
              const Text('Ask me anything',
                  style: TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.w600)),
              const SizedBox(height: 8),
              const Text(
                'I\'m a fully offline assistant running on your device.\nType a question below to get started.',
                textAlign: TextAlign.center,
                style: TextStyle(color: Color(0xFF94A3B8), fontSize: 14, height: 1.5),
              ),
              const SizedBox(height: 24),
              _SuggestionChip(
                label: 'Explain quantum entanglement simply',
                onTap: () {
                  _inputController.text = 'Explain quantum entanglement simply';
                  _sendChatMessage();
                },
              ),
              const SizedBox(height: 8),
              _SuggestionChip(
                label: 'What is the difference between ML and AI?',
                onTap: () {
                  _inputController.text =
                      'What is the difference between ML and AI?';
                  _sendChatMessage();
                },
              ),
              const SizedBox(height: 8),
              _SuggestionChip(
                label: 'Write a short poem about the monsoon',
                onTap: () {
                  _inputController.text =
                      'Write a short poem about the monsoon';
                  _sendChatMessage();
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildPdfEmptyState() {
    return Expanded(
      child: Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 32),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: const Color(0xFF6366F1).withOpacity(0.1),
                  shape: BoxShape.circle,
                ),
                child: const Icon(Icons.picture_as_pdf_rounded,
                    color: Color(0xFF6366F1), size: 40),
              ),
              const SizedBox(height: 20),
              const Text('No document loaded',
                  style: TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.w600)),
              const SizedBox(height: 8),
              const Text(
                'Upload a PDF and I\'ll index it so you can ask questions about its contents.',
                textAlign: TextAlign.center,
                style: TextStyle(color: Color(0xFF94A3B8), fontSize: 14, height: 1.5),
              ),
              const SizedBox(height: 24),
              ElevatedButton.icon(
                onPressed: _pickPdf,
                icon: const Icon(Icons.upload_file_rounded),
                label: const Text('Upload PDF'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF6366F1),
                  foregroundColor: Colors.white,
                  padding:
                      const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12)),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildPdfLoading() {
    return Container(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const SizedBox(
                  width: 16,
                  height: 16,
                  child: CircularProgressIndicator(
                      strokeWidth: 2, color: Color(0xFF6366F1))),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  _indexProgress != null && _indexProgress! < 1.0
                      ? 'Indexing ${(_indexProgress! * 100).toInt()}%…'
                      : 'Processing PDF…',
                  style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 13),
                ),
              ),
            ],
          ),
          if (_indexProgress != null) ...[
            const SizedBox(height: 8),
            LinearProgressIndicator(
              value: _indexProgress,
              backgroundColor: const Color(0xFF1E293B),
              color: const Color(0xFF6366F1),
              minHeight: 4,
            ),
          ],
        ],
      ),
    );
  }

  // ── Message list ──────────────────────────────────────────────────────────

  Widget _buildMessageList() {
    final msgs   = _currentMode == _AppMode.chat ? _chatMessages : _pdfMessages;
    final scroll = _currentMode == _AppMode.chat ? _chatScroll   : _pdfScroll;

    if (msgs.isEmpty) return const SizedBox.shrink();

    return ListView.builder(
      controller: scroll,
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
      itemCount: msgs.length,
      itemBuilder: (_, i) => _MessageBubble(message: msgs[i]),
    );
  }

  // ── Input bar ─────────────────────────────────────────────────────────────

  Widget _buildInputBar() {
    final isChat   = _currentMode == _AppMode.chat;
    final canSend  = !_answering &&
        !_modelLoading &&
        (isChat || (!_pdfLoading && _vectorStore.isNotEmpty));

    final void Function()? onSend = canSend
        ? (isChat ? _sendChatMessage : _sendPdfMessage)
        : null;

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
                hintText: isChat
                    ? 'Ask anything…'
                    : (_vectorStore.isEmpty
                        ? 'Upload a PDF first…'
                        : 'Ask about the document…'),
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
              onSubmitted: canSend ? (_) => onSend!() : null,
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
                    onPressed: onSend,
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

  // ── Error banner ──────────────────────────────────────────────────────────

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
}

// ── Mode tab button ───────────────────────────────────────────────────────────

class _ModeTab extends StatelessWidget {
  final String   label;
  final IconData icon;
  final bool     selected;
  final VoidCallback? onTap;

  const _ModeTab({
    required this.label,
    required this.icon,
    required this.selected,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: GestureDetector(
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          padding: const EdgeInsets.symmetric(vertical: 10),
          decoration: BoxDecoration(
            color: selected
                ? const Color(0xFF6366F1)
                : const Color(0xFF0F172A),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon,
                  size: 16,
                  color: selected ? Colors.white : const Color(0xFF64748B)),
              const SizedBox(width: 6),
              Text(
                label,
                style: TextStyle(
                  color: selected ? Colors.white : const Color(0xFF64748B),
                  fontSize: 13,
                  fontWeight: selected ? FontWeight.w600 : FontWeight.normal,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ── Suggestion chip ───────────────────────────────────────────────────────────

class _SuggestionChip extends StatelessWidget {
  final String       label;
  final VoidCallback onTap;

  const _SuggestionChip({required this.label, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      child: GestureDetector(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
          decoration: BoxDecoration(
            color: const Color(0xFF1E293B),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: const Color(0xFF334155)),
          ),
          child: Row(
            children: [
              const Icon(Icons.lightbulb_outline_rounded,
                  size: 14, color: Color(0xFF6366F1)),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  label,
                  style: const TextStyle(
                      color: Color(0xFFCBD5E1), fontSize: 13),
                ),
              ),
              const Icon(Icons.arrow_forward_ios_rounded,
                  size: 12, color: Color(0xFF475569)),
            ],
          ),
        ),
      ),
    );
  }
}

// ── Live timer (shown while generating) ──────────────────────────────────────

class _LiveTimer extends StatelessWidget {
  final int elapsedMs;
  const _LiveTimer({required this.elapsedMs});

  String _format(int ms) {
    final s      = ms ~/ 1000;
    final m      = s  ~/ 60;
    final tenths = (ms % 1000) ~/ 100;
    return '${m.toString().padLeft(2, '0')}:${(s % 60).toString().padLeft(2, '0')}.$tenths';
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        const SizedBox(
          width: 14, height: 14,
          child: CircularProgressIndicator(
              strokeWidth: 1.5, color: Color(0xFF6366F1)),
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

// ── Message bubble ────────────────────────────────────────────────────────────

class _MessageBubble extends StatefulWidget {
  final ChatMessage message;
  const _MessageBubble({required this.message});

  @override
  State<_MessageBubble> createState() => _MessageBubbleState();
}

class _MessageBubbleState extends State<_MessageBubble> {
  bool _showSources = false;

  Widget _renderContent(String content, bool isStreaming) {
    if (content.isEmpty && isStreaming) {
      return const Text('▌',
          style: TextStyle(color: Colors.white, fontSize: 14));
    }
    if (isStreaming) {
      return Text(content,
          style: const TextStyle(
              color: Colors.white, fontSize: 14, height: 1.5));
    }
    return MarkdownBody(
      data: content,
      selectable: true,
      styleSheet: MarkdownStyleSheet(
        p: const TextStyle(color: Colors.white, fontSize: 14, height: 1.5),
        h1: const TextStyle(
            color: Colors.white, fontSize: 20, fontWeight: FontWeight.bold),
        h2: const TextStyle(
            color: Colors.white, fontSize: 17, fontWeight: FontWeight.bold),
        h3: const TextStyle(
            color: Colors.white, fontSize: 15, fontWeight: FontWeight.w600),
        strong:
            const TextStyle(color: Colors.white, fontWeight: FontWeight.bold),
        em: const TextStyle(
            color: Color(0xFFE2E8F0), fontStyle: FontStyle.italic),
        code: const TextStyle(
            color: Color(0xFF7DD3FC),
            backgroundColor: Color(0xFF0F172A),
            fontSize: 13),
        codeblockDecoration: BoxDecoration(
          color: const Color(0xFF0F172A),
          borderRadius: BorderRadius.circular(8),
        ),
        listBullet:
            const TextStyle(color: Color(0xFF6366F1), fontSize: 14),
        blockquote:
            const TextStyle(color: Color(0xFF94A3B8), fontSize: 14),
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
        top: 6, bottom: 6,
        left:  isUser ? 48 : 0,
        right: isUser ? 0  : 48,
      ),
      child: Column(
        crossAxisAlignment:
            isUser ? CrossAxisAlignment.end : CrossAxisAlignment.start,
        children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
            decoration: BoxDecoration(
              color: isUser
                  ? const Color(0xFF6366F1)
                  : const Color(0xFF1E293B),
              borderRadius: BorderRadius.circular(14),
            ),
            child: isUser
                ? Text(widget.message.content,
                    style: const TextStyle(color: Colors.white, fontSize: 14))
                : Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      _renderContent(
                          widget.message.content, widget.message.isStreaming),
                      if (widget.message.isStreaming) ...[
                        const SizedBox(height: 6),
                        const SizedBox(
                          width: 14, height: 14,
                          child: CircularProgressIndicator(
                              strokeWidth: 1.5, color: Color(0xFF6366F1)),
                        ),
                      ],
                      if (!widget.message.isStreaming &&
                          widget.message.generationMs != null) ...[
                        const SizedBox(height: 8),
                        _GenerationTimeBadge(
                            ms: widget.message.generationMs!),
                      ],
                    ],
                  ),
          ),
          if (!isUser && widget.message.sourcePreviews.isNotEmpty) ...[
            const SizedBox(height: 4),
            GestureDetector(
              onTap: () =>
                  setState(() => _showSources = !_showSources),
              child: Text(
                _showSources
                    ? '▲ Hide sources'
                    : '▼ Show sources (${widget.message.sourcePreviews.length})',
                style: const TextStyle(
                    color: Color(0xFF6366F1), fontSize: 12),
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

// ── Generation time badge ─────────────────────────────────────────────────────

class _GenerationTimeBadge extends StatelessWidget {
  final int ms;
  const _GenerationTimeBadge({required this.ms});

  String _format(int ms) {
    if (ms < 1000) return '${ms}ms';
    return '${(ms / 1000.0).toStringAsFixed(1)}s';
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

extension on VectorStore {
  bool get isNotEmpty => !isEmpty;
}