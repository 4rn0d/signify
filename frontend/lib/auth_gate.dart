import 'package:flutter/material.dart';

import 'pages/auth/login_page.dart';
import 'services/auth_service.dart';

class AuthGate extends StatefulWidget {
  const AuthGate({
    super.key,
    required this.menu,
    this.authStatus,
    this.onAuthenticated,
    this.onUnauthenticated,
  });

  final Widget menu;
  final Stream<bool>? authStatus;
  final VoidCallback? onAuthenticated;
  final VoidCallback? onUnauthenticated;

  @override
  State<AuthGate> createState() => _AuthGateState();
}

class _AuthGateState extends State<AuthGate> {
  late final Stream<bool> _authStatus;
  bool _wasAuthenticated = false;

  @override
  void initState() {
    super.initState();
    _authStatus =
        widget.authStatus ??
        AuthService().authStateChanges.map((user) => user != null);
  }

  @override
  Widget build(BuildContext context) {
    return StreamBuilder<bool>(
      stream: _authStatus,
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting) {
          return const Scaffold(
            body: Center(child: CircularProgressIndicator()),
          );
        }
        if (snapshot.data == true) {
          if (!_wasAuthenticated) {
            _wasAuthenticated = true;
            WidgetsBinding.instance.addPostFrameCallback((_) {
              if (mounted) widget.onAuthenticated?.call();
            });
          }
          return widget.menu;
        }
        if (_wasAuthenticated) {
          _wasAuthenticated = false;
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted) widget.onUnauthenticated?.call();
          });
        }
        return const LoginPage();
      },
    );
  }
}
