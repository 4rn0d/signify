import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/services/letter_recognizer.dart';
import 'package:frontend/services/word_recognizer.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  final image = Uint8List.fromList([1, 2, 3]);
  final letterJson = jsonEncode({
    'hand': true,
    'letter': 'B',
    'confidence': 0.9,
  });

  test('sends the cached token, and a fresh one after a 401', () async {
    final refreshes = <bool>[];
    final sentTokens = <String?>[];
    final recognizer = LetterRecognizer(
      serverUrl: 'http://server.test:8000',
      idToken: ({bool forceRefresh = false}) async {
        refreshes.add(forceRefresh);
        return forceRefresh ? 'fresh' : 'stale';
      },
      client: MockClient((request) async {
        sentTokens.add(request.headers['Authorization']);
        return request.headers['Authorization'] == 'Bearer fresh'
            ? http.Response(letterJson, 200)
            : http.Response('{}', 401);
      }),
    );

    final prediction = await recognizer.recognize(image);

    expect(prediction.letter, 'B');
    expect(refreshes, [false, true]);
    expect(sentTokens, ['Bearer stale', 'Bearer fresh']);
  });

  test('sends no Authorization header when signed out', () async {
    late http.Request sent;
    final recognizer = LetterRecognizer(
      serverUrl: 'http://server.test:8000',
      idToken: ({bool forceRefresh = false}) async => null,
      client: MockClient((request) async {
        sent = request;
        return http.Response(letterJson, 200);
      }),
    );

    await recognizer.recognize(image);

    expect(sent.headers.containsKey('Authorization'), isFalse);
  });

  test('explains a 401 that survives the refresh', () {
    final recognizer = LetterRecognizer(
      serverUrl: 'http://server.test:8000',
      idToken: ({bool forceRefresh = false}) async => 'token',
      client: MockClient((_) async => http.Response('{}', 401)),
    );

    expect(
      recognizer.recognize(image),
      throwsA(
        isA<LetterServerException>().having(
          (e) => e.message,
          'message',
          contains('Sign in again'),
        ),
      ),
    );
  });

  test('explains a 403 as an account that is not allowed', () {
    final recognizer = WordRecognizer(
      serverUrl: 'http://server.test:8000',
      idToken: ({bool forceRefresh = false}) async => 'token',
      client: MockClient((_) async => http.Response('{}', 403)),
    );

    expect(
      recognizer.recognize(image),
      throwsA(
        isA<WordServerException>().having(
          (e) => e.message,
          'message',
          contains('not allowed'),
        ),
      ),
    );
  });
}
