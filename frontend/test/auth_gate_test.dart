import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/auth_gate.dart';

void main() {
  testWidgets('notifies once when authentication changes', (
    WidgetTester tester,
  ) async {
    final authStatus = StreamController<bool>();
    var authenticatedCalls = 0;
    var unauthenticatedCalls = 0;

    await tester.pumpWidget(
      MaterialApp(
        home: AuthGate(
          menu: const Text('Menu'),
          authStatus: authStatus.stream,
          onAuthenticated: () => authenticatedCalls++,
          onUnauthenticated: () => unauthenticatedCalls++,
        ),
      ),
    );
    authStatus.add(true);
    await tester.pump();
    await tester.pump();

    expect(find.text('Menu'), findsOneWidget);
    expect(authenticatedCalls, 1);

    authStatus.add(false);
    await tester.pump();
    await tester.pump();

    expect(unauthenticatedCalls, 1);
    await authStatus.close();
  });
}
