import 'package:firebase_auth/firebase_auth.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

/// Returns the signed-in user's Firebase ID token, or null when signed out.
/// [forceRefresh] asks Firebase for a new one instead of the cached token.
typedef IdTokenProvider = Future<String?> Function({bool forceRefresh});

/// The sign server (backend/server.py) checks this token on /letter and /word
/// when it runs with --firebase-project. Firebase caches the token and renews
/// it about every hour, so calling this per frame costs nothing.
Future<String?> firebaseIdToken({bool forceRefresh = false}) async {
  if (Firebase.apps.isEmpty) return null;
  final user = FirebaseAuth.instance.currentUser;
  if (user == null) return null;
  try {
    return await user.getIdToken(forceRefresh);
  } on FirebaseException {
    return null;
  }
}

/// POSTs [body] with `Authorization: Bearer <ID token>`. A 401 can mean the
/// cached token just expired, so it retries once with a fresh token.
Future<http.Response> postToSignServer(
  http.Client client,
  Uri url,
  Uint8List body,
  IdTokenProvider idToken,
) async {
  Future<http.Response> send({required bool refresh}) async {
    final token = await idToken(forceRefresh: refresh);
    return client.post(
      url,
      headers: {
        'Content-Type': 'application/octet-stream',
        if (token != null) 'Authorization': 'Bearer $token',
      },
      body: body,
    );
  }

  final response = await send(refresh: false);
  return response.statusCode == 401 ? send(refresh: true) : response;
}

/// User-facing text for the server's auth refusals, or null for other codes.
String? signServerAuthMessage(int statusCode) => switch (statusCode) {
  401 => 'Sign in again to use the sign server.',
  403 => 'Your account is not allowed to use the sign server.',
  _ => null,
};
