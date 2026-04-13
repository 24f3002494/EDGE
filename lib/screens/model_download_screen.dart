// lib/screens/model_download_screen.dart

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:percent_indicator/percent_indicator.dart';
import 'home_screen.dart';

// Gemma 4 E2B Q4 (RECOMMENDED)
const _modelUrl =
'https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-UD-Q4_K_XL.gguf';

const _modelFileName = 'gemma4-e2b-q4.gguf';

class ModelDownloadScreen extends StatefulWidget {
  const ModelDownloadScreen({super.key});

  @override
  State<ModelDownloadScreen> createState() => _ModelDownloadScreenState();
}

class _ModelDownloadScreenState extends State<ModelDownloadScreen> {
  double _progress = 0;
  String _status = 'Ready to download';
  bool _downloading = false;
  bool _error = false;

  Future<String> get _modelPath async {
    final dir = await getApplicationDocumentsDirectory();
    return '${dir.path}/$_modelFileName';
  }

  Future<void> _download() async {
    setState(() {
      _downloading = true;
      _error = false;
      _status = 'Connecting…';
      _progress = 0;
    });

    try {
      final path = await _modelPath;
      final request = http.Request('GET', Uri.parse(_modelUrl));
      final response = await request.send();

      if (response.statusCode != 200) {
        throw Exception('HTTP ${response.statusCode}');
      }

      final total = response.contentLength ?? 0;
      int received = 0;

      final file = File(path);
      final sink = file.openWrite();

      await for (final chunk in response.stream) {
        sink.add(chunk);
        received += chunk.length;
        if (total > 0) {
          setState(() {
            _progress = received / total;
            _status =
                '${(received / 1e6).toStringAsFixed(0)} MB / ${(total / 1e6).toStringAsFixed(0)} MB';
          });
        }
      }

      await sink.flush();
      await sink.close();

final downloadedFile = File(path);
final fileSize = await downloadedFile.length();

if (fileSize < 3000000000) { // < 1GB → definitely incomplete
  await downloadedFile.delete();
  throw Exception('Download incomplete. File too small.');
}
      setState(() {
        _progress = 1.0;
        _status = 'Download complete!';
        _downloading = false;
      });

      await Future.delayed(const Duration(milliseconds: 600));

      if (mounted) {
        Navigator.of(context).pushReplacement(
          MaterialPageRoute(
            builder: (_) => HomeScreen(modelPath: path),
          ),
        );
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _downloading = false;
          _error = true;
          _status = 'Error: $e';
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0F172A),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 40),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const Icon(Icons.school_rounded, size: 72, color: Color(0xFF6366F1)),
              const SizedBox(height: 24),
              const Text(
                'Study Assistant',
                style: TextStyle(
                  fontSize: 28,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 8),
              const Text(
                'Fully offline — your documents never leave your device.',
                textAlign: TextAlign.center,
                style: TextStyle(color: Color(0xFF94A3B8), fontSize: 14),
              ),
              const SizedBox(height: 48),
              Container(
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: const Color(0xFF1E293B),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('One-time setup',
                        style: TextStyle(
                            color: Colors.white,
                            fontWeight: FontWeight.w600,
                            fontSize: 16)),
                    const SizedBox(height: 8),
                    const Text(
                      'Downloads the Phi-3 Mini language model (~2.2 GB). '
                      'Requires WiFi. Stored on your device — never downloaded again.',
                      style:
                          TextStyle(color: Color(0xFF94A3B8), fontSize: 13, height: 1.5),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 40),
              if (_downloading) ...[
                CircularPercentIndicator(
                  radius: 60,
                  lineWidth: 8,
                  percent: _progress,
                  center: Text(
                    '${(_progress * 100).toInt()}%',
                    style: const TextStyle(
                        color: Colors.white,
                        fontWeight: FontWeight.bold,
                        fontSize: 18),
                  ),
                  progressColor: const Color(0xFF6366F1),
                  backgroundColor: const Color(0xFF1E293B),
                ),
                const SizedBox(height: 16),
                Text(_status,
                    style: const TextStyle(
                        color: Color(0xFF94A3B8), fontSize: 13)),
              ] else ...[
                if (_error)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 16),
                    child: Text(
                      _status,
                      style: const TextStyle(color: Colors.redAccent),
                      textAlign: TextAlign.center,
                    ),
                  ),
                SizedBox(
                  width: double.infinity,
                  height: 52,
                  child: ElevatedButton.icon(
                    onPressed: _download,
                    icon: const Icon(Icons.download_rounded),
                    label: Text(_error ? 'Retry Download' : 'Download Model'),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF6366F1),
                      foregroundColor: Colors.white,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}