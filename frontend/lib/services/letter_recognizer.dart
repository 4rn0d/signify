import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import 'sign_server_auth.dart';

/// What the letter server saw in one camera frame.
class LetterPrediction {
  const LetterPrediction({
    required this.handFound,
    this.letter,
    this.confidence = 0,
  });

  final bool handFound;
  final String? letter;
  final double confidence;

  String describe() => handFound
      ? 'Seen: $letter (${(confidence * 100).round()}%)'
      : 'No hand detected';
}

class LetterServerException implements Exception {
  const LetterServerException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Sends camera frames to the sign server (backend/server.py), which runs the
/// same pipeline as the Python letter demo.
///
/// Every request carries the user's Firebase ID token (sign_server_auth.dart),
/// which the deployed server requires.
///
/// The server address defaults to the deployed server on Odin
/// (deploy/compose.yaml). Override it at build time, e.g. to
/// use a server running on this machine, or from the Android emulator, which
/// reaches the host at 10.0.2.2:
///   flutter run --dart-define=LETTER_SERVER=http://127.0.0.1:8000
///   flutter run --dart-define=LETTER_SERVER=http://10.0.2.2:8000
class LetterRecognizer {
  LetterRecognizer({
    String? serverUrl,
    http.Client? client,
    IdTokenProvider? idToken,
  }) : _endpoint = Uri.parse(
         serverUrl ??
             const String.fromEnvironment(
               'LETTER_SERVER',
               defaultValue: defaultServer,
             ),
       ).resolve('/letter'),
       _client = client ?? http.Client(),
       _idToken = idToken ?? firebaseIdToken;

  /// The sign server deployed on Odin (deploy/compose.yaml).
  static const defaultServer = 'http://10.0.0.18:8000';

  final Uri _endpoint;
  final http.Client _client;
  final IdTokenProvider _idToken;

  Future<LetterPrediction> recognize(Uint8List image) async {
    final http.Response response;
    try {
      response = await postToSignServer(
        _client,
        _endpoint,
        image,
        _idToken,
      ).timeout(const Duration(seconds: 5));
    } on TimeoutException {
      throw const LetterServerException('Letter server is not responding.');
    } catch (_) {
      throw const LetterServerException(
        'Letter server unreachable. Check your connection.',
      );
    }

    final authMessage = signServerAuthMessage(response.statusCode);
    if (authMessage != null) throw LetterServerException(authMessage);
    if (response.statusCode != 200) {
      throw LetterServerException(
        'Letter server error (${response.statusCode}).',
      );
    }

    final json = jsonDecode(response.body) as Map<String, dynamic>;
    final handFound = json['hand'] == true;
    return LetterPrediction(
      handFound: handFound,
      letter: handFound ? json['letter'] as String? : null,
      confidence: handFound ? (json['confidence'] as num).toDouble() : 0,
    );
  }

  void close() => _client.close();
}
