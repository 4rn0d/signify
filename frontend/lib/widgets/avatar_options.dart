import 'package:flutter/material.dart';

class AvatarOption {
  const AvatarOption(this.id, this.icon, this.color);

  /// Stable id stored in Firestore (users/{uid}.iconId). Never rename or
  /// reuse an id, or users who picked it will get a different icon.
  final String id;
  final IconData icon;
  final Color color;
}

// The first option is the default when the user has no saved iconId.
// Keep in sync with the list in the profile page (and the Firestore rules
// if they restrict iconId values).
const avatarOptions = <AvatarOption>[
  AvatarOption('person', Icons.person, Colors.indigo),
  AvatarOption('face', Icons.face, Colors.teal),
  AvatarOption('pets', Icons.pets, Colors.orange),
  AvatarOption('rocket', Icons.rocket_launch, Colors.deepPurple),
  AvatarOption('star', Icons.star, Colors.amber),
  AvatarOption('nature', Icons.emoji_nature, Colors.green),
  AvatarOption('gamepad', Icons.sports_esports, Colors.red),
  AvatarOption('music', Icons.music_note, Colors.pink),
  AvatarOption('wave', Icons.waving_hand, Colors.blue),
  AvatarOption('fire', Icons.local_fire_department, Colors.deepOrange),
  AvatarOption('diamond', Icons.diamond, Colors.cyan),
  AvatarOption('heart', Icons.favorite, Colors.redAccent),
];

/// The option for [iconId], or the first one if it is null or unknown.
AvatarOption avatarOptionFor(String? iconId) {
  return avatarOptions.firstWhere(
        (option) => option.id == iconId,
    orElse: () => avatarOptions.first,
  );
}