// lib/main.dart

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'screens/home_screen.dart';
import 'screens/model_download_screen.dart';

const _modelFileName = 'gemma4-e2b-q4.gguf';
void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const StudyAssistantApp());
}

class StudyAssistantApp extends StatelessWidget {
  const StudyAssistantApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Study Assistant',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        colorScheme: ColorScheme.dark(
          primary: const Color(0xFF6366F1),
          surface: const Color(0xFF1E293B),
        ),
        scaffoldBackgroundColor: const Color(0xFF0F172A),
      ),
      home: const _SplashRouter(),
    );
  }
}

/// Checks if the GGUF model already exists on device.
/// If yes → go straight to HomeScreen.
/// If no  → show ModelDownloadScreen.
class _SplashRouter extends StatefulWidget {
  const _SplashRouter();

  @override
  State<_SplashRouter> createState() => _SplashRouterState();
}

class _SplashRouterState extends State<_SplashRouter> {
  @override
  void initState() {
    super.initState();
    _route();
  }

  Future<void> _route() async {
  final dir = await getApplicationDocumentsDirectory();
  String modelPath = '${dir.path}/$_modelFileName';

  if (!File(modelPath).existsSync()) {
    final externalPath = '/sdcard/Android/data/com.example.study_assistant/files/$_modelFileName';
    if (File(externalPath).existsSync()) {
      modelPath = externalPath;
    }
  }

  final exists = File(modelPath).existsSync();
  if (!mounted) return;

  Navigator.of(context).pushReplacement(
    MaterialPageRoute(
      builder: (_) => exists
          ? HomeScreen(modelPath: modelPath)
          : const ModelDownloadScreen(),
    ),
  );
}

  @override
  Widget build(BuildContext context) {
    return const Scaffold(
      backgroundColor: Color(0xFF0F172A),
      body: Center(
        child: CircularProgressIndicator(color: Color(0xFF6366F1)),
      ),
    );
  }
}