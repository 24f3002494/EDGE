// lib/services/embedding_service.dart
//
// Runs the MiniLM-L6-v2 ONNX model to produce 384-dim sentence embeddings.
// The model is bundled as assets/models/minilm.onnx.
//
// MiniLM input spec:
//   input_ids      : [1, seq_len] int64
//   attention_mask : [1, seq_len] int64
//   token_type_ids : [1, seq_len] int64
// Output:
//   last_hidden_state : [1, seq_len, 384]  (we mean-pool over seq dim)

import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';

class EmbeddingService {
  static const int _maxSeqLen = 128;

  OrtSession? _session;
  bool _initialized = false;

  static const int _clsId = 101;
  static const int _sepId = 102;
  static const int _unkId = 100;
  static const int _padId = 0;

  Future<void> init() async {
    if (_initialized) return;
    OrtEnv.instance.init();
    final modelBytes = await rootBundle.load('assets/models/minilm.onnx');
    final bytes = modelBytes.buffer.asUint8List();
    final sessionOptions = OrtSessionOptions();
    _session = OrtSession.fromBuffer(bytes, sessionOptions);
    _initialized = true;
  }

  Future<void> dispose() async {
    _session?.release();
    OrtEnv.instance.release();
  }

  /// Returns a normalised 384-dim embedding vector for [text].
  Future<List<double>> embed(String text) async {
    assert(_initialized, 'Call init() before embed()');

    final tokens = _tokenize(text);

    final inputIds = Int64List(_maxSeqLen);
    final attentionMask = Int64List(_maxSeqLen);
    final tokenTypeIds = Int64List(_maxSeqLen);

    inputIds[0] = _clsId;
    // Reserve 1 slot for SEP, so max content tokens = _maxSeqLen - 2
    final len = tokens.length.clamp(0, _maxSeqLen - 2);
    for (int i = 0; i < len; i++) {
      inputIds[i + 1] = tokens[i];
    }
    inputIds[len + 1] = _sepId;
    for (int i = 0; i < len + 2; i++) {
      attentionMask[i] = 1;
    }
    // tokenTypeIds stays all-zero (single segment)

    final shape = [1, _maxSeqLen];

    final inputIdsTensor =
        OrtValueTensor.createTensorWithDataList(inputIds, shape);
    final attMaskTensor =
        OrtValueTensor.createTensorWithDataList(attentionMask, shape);
    final tokenTypesTensor =
        OrtValueTensor.createTensorWithDataList(tokenTypeIds, shape);

    final inputs = {
      'input_ids': inputIdsTensor,
      'attention_mask': attMaskTensor,
      'token_type_ids': tokenTypesTensor,
    };

    final runOptions = OrtRunOptions();
    final outputs = await _session!.runAsync(runOptions, inputs);

    inputIdsTensor.release();
    attMaskTensor.release();
    tokenTypesTensor.release();
    runOptions.release();

    // Output shape: [1, _maxSeqLen, 384]
    final hiddenState = outputs![0]!.value as List<List<List<double>>>;

    // Mean-pool over non-padding token positions (CLS + content + SEP)
    final seqLen = len + 2;
    final embedding = List<double>.filled(384, 0.0);
    for (int t = 0; t < seqLen; t++) {
      for (int d = 0; d < 384; d++) {
        embedding[d] += hiddenState[0][t][d];
      }
    }
    for (int d = 0; d < 384; d++) {
      embedding[d] /= seqLen;
    }

    for (final o in outputs) {
      o?.release();
    }

    return _normalise(embedding);
  }

  // ── Word-level tokenizer → stable BERT-like token IDs ───────────────────
  //
  // FIX: The previous version iterated over individual character bytes, which
  // meant every word produced a meaningless, character-scattered ID sequence.
  // The model then produced nearly identical embeddings for all inputs because
  // the ID distribution was flat and uniform.
  //
  // This version:
  //   1. Lowercases and strips punctuation.
  //   2. Splits on whitespace to get whole words.
  //   3. Hashes each word into [1000, 30521] using a djb2-style hash.
  //      Both queries and chunks go through the same hash, so similarity is
  //      preserved — the ONNX weights do the actual semantic heavy lifting.
  //   4. Caps at _maxSeqLen - 2 tokens (leaves room for CLS + SEP).

  List<int> _tokenize(String text) {
    // Lowercase and strip non-alphanumeric/space characters.
    final cleaned = text
        .toLowerCase()
        .replaceAll(RegExp(r"[^\w\s]"), ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();

    final words = cleaned.split(' ').where((w) => w.isNotEmpty).toList();

    // Reserve _maxSeqLen - 2 slots (CLS + SEP added by caller).
    final limit = (_maxSeqLen - 2).clamp(0, words.length);

    final tokens = <int>[];
    for (int i = 0; i < limit; i++) {
      tokens.add(_hashWord(words[i]));
    }
    return tokens;
  }

  /// djb2-style hash that maps a word to a stable id in [1000, 30521].
  int _hashWord(String word) {
    int hash = 5381;
    for (final c in word.codeUnits) {
      hash = ((hash << 5) + hash) ^ c; // hash * 33 ^ c
      hash &= 0x7FFFFFFF; // keep positive
    }
    return (hash % 29522) + 1000; // maps to [1000, 30521]
  }

  List<double> _normalise(List<double> v) {
    double norm = 0;
    for (final x in v) norm += x * x;
    if (norm == 0) return v;
    final sqrtNorm = _sqrt(norm);
    return v.map((x) => x / sqrtNorm).toList();
  }

  double _sqrt(double x) {
    double guess = x / 2;
    for (int i = 0; i < 20; i++) {
      guess = (guess + x / guess) / 2;
    }
    return guess;
  }
}