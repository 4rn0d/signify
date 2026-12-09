import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/services/word_recognizer.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

WordRecognizer _recognizer(http.Response Function(http.Request) handler) =>
    WordRecognizer(
      serverUrl: 'http://server.test:8000',
      client: MockClient((request) async => handler(request)),
      idToken: ({bool forceRefresh = false}) async => 'token',
    );

void main() {
  final video = Uint8List.fromList([1, 2, 3]);

  test('posts the video to /word and parses the top guesses', () async {
    late http.Request sent;
    final recognizer = _recognizer((request) {
      sent = request;
      return http.Response(
        jsonEncode({
          'person': true,
          'word': 'HELLO',
          'confidence': 0.97,
          'top': [
            ['HELLO', 0.97],
            ['BED1', 0.01],
          ],
          'frames': 54,
        }),
        200,
      );
    });

    final prediction = await recognizer.recognize(video);

    expect(sent.url.toString(), 'http://server.test:8000/word');
    expect(sent.bodyBytes, video);
    expect(sent.headers['Authorization'], 'Bearer token');
    expect(prediction.personFound, isTrue);
    expect(prediction.gloss, 'HELLO');
    expect(prediction.confidence, 0.97);
    expect(prediction.top, [('HELLO', 0.97), ('BED1', 0.01)]);
  });

  test('reports when nobody was visible', () async {
    final recognizer = _recognizer(
      (_) => http.Response(
        jsonEncode({'person': false, 'frames': 3, 'seconds': 0.1}),
        200,
      ),
    );

    final prediction = await recognizer.recognize(video);

    expect(prediction.personFound, isFalse);
    expect(prediction.gloss, isNull);
    expect(prediction.top, isEmpty);
  });

  test('explains a 503 as the word model not being loaded', () {
    final recognizer = _recognizer(
      (_) => http.Response(jsonEncode({'error': 'x'}), 503),
    );

    expect(
      recognizer.recognize(video),
      throwsA(
        isA<WordServerException>().having(
          (error) => error.message,
          'message',
          contains('word model is not loaded'),
        ),
      ),
    );
  });
}
