import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import 'letter_recognizer.dart';
import 'sign_server_auth.dart';

/// What the sign server saw in one recorded video.
class WordPrediction {
  const WordPrediction({
    required this.personFound,
    this.gloss,
    this.confidence = 0,
    this.top = const [],
    this.frames,
    this.processingSeconds,
  });

  /// False when nobody was visible in most of the video: the server then
  /// returns no word at all.
  final bool personFound;

  /// The most likely ASL Citizen gloss, e.g. "BED1" (see models/sign_words.dart).
  final String? gloss;
  final double confidence;

  /// Up to 5 (gloss, probability) pairs, most likely first.
  final List<(String, double)> top;

  /// Frames the server decoded, and its own processing time (debug info).
  final int? frames;
  final double? processingSeconds;

  factory WordPrediction.fromJson(Map<String, dynamic> json) {
    final gloss = json['word'];
    final rawTop = json['top'];
    return WordPrediction(
      personFound: json['person'] == true,
      gloss: gloss is String ? gloss : null,
      confidence: (json['confidence'] as num?)?.toDouble() ?? 0,
      top: rawTop is List
          ? [
              for (final entry in rawTop)
                if (entry is List &&
                    entry.length == 2 &&
                    entry[0] is String &&
                    entry[1] is num)
                  (entry[0] as String, (entry[1] as num).toDouble()),
            ]
          : const [],
      frames: (json['frames'] as num?)?.toInt(),
      processingSeconds: (json['processing_seconds'] as num?)?.toDouble(),
    );
  }
}

class WordServerException implements Exception {
  const WordServerException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Sends a short video of one sign to the sign server (backend/server.py,
/// POST /word), which runs the same pipeline as the Python word demo.
///
/// Same server as [LetterRecognizer], the same `LETTER_SERVER` override and
/// the same Firebase ID token.
/// The word model needs the server's GPU and privately shared weights: when
/// they are missing, the server still answers letters and /word returns 503.
class WordRecognizer {
  WordRecognizer({
    String? serverUrl,
    http.Client? client,
    IdTokenProvider? idToken,
  }) : _endpoint = Uri.parse(
         serverUrl ??
             const String.fromEnvironment(
               'LETTER_SERVER',
               defaultValue: LetterRecognizer.defaultServer,
             ),
       ).resolve('/word'),
       _client = client ?? http.Client(),
       _idToken = idToken ?? firebaseIdToken;

  /// The model was trained on 4 s recordings (record_seconds in its card).
  static const recordDuration = Duration(seconds: 4);

  final Uri _endpoint;
  final http.Client _client;
  final IdTokenProvider _idToken;

  Future<WordPrediction> recognize(Uint8List video) async {
    final http.Response response;
    try {
      response = await postToSignServer(_client, _endpoint, video, _idToken)
          // Pose detection runs on every frame: 1-2 s on the server's GPU,
          // plus the upload.
          .timeout(const Duration(seconds: 30));
    } on TimeoutException {
      throw const WordServerException('Sign server is not responding.');
    } catch (_) {
      throw const WordServerException(
        'Sign server unreachable. Check your connection.',
      );
    }

    final authMessage = signServerAuthMessage(response.statusCode);
    if (authMessage != null) throw WordServerException(authMessage);
    if (response.statusCode == 503) {
      throw const WordServerException(
        'The word model is not loaded on the sign server.',
      );
    }
    if (response.statusCode == 400) {
      throw const WordServerException(
        'The server could not read the video. Try again.',
      );
    }
    if (response.statusCode != 200) {
      throw WordServerException('Sign server error (${response.statusCode}).');
    }

    try {
      return WordPrediction.fromJson(
        jsonDecode(response.body) as Map<String, dynamic>,
      );
    } on Object {
      throw const WordServerException(
        'Unexpected answer from the sign server.',
      );
    }
  }

  void close() => _client.close();
}
