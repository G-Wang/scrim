# Showcase

## Dexterity

[Knuckle roll](showcase/knuckle-roll.gif) · [Pen pass](showcase/pen-pass.gif) · [Coin still](showcase/knuckle-roll.jpg) · [Pen still](showcase/pen-pass.jpg)

Follow the coin from the index finger to the little finger. When it disappears from the top view, the palm view shows the thumb catching it and carrying it back. Both cameras sample one replay. The pen travels from the index and middle fingers to the ring and little fingers, then back.

### How the hand works

1. **Pose.** The study records the wrist and 21 finger joint coordinates. Scrim applies [joint limits](../crates/scrim-anim/src/retarget/constraints.rs) and evaluates the [skeleton and skin palette](../crates/scrim-anim/src/skeleton.rs).
2. **Contact.** The recording contains only the initial state of the prop. The study's own 240 Hz solver advances the coin or pen under gravity, friction and contact with the moving hand. The hand follows its prescribed motion without recoil.
3. **Skin.** The study supplies the procedural hand, five nails and materials. Scrim's [dual-quaternion skinning and tissue deformation](../crates/scrim-render-ir/src/mesh/skin.rs) move the mesh. The study adds local compression around each contact for display. These surface corrections do not feed back into the prop simulation.

### Try a contact check

A fingertip can pass a distance check while touching the wrong face of a thin coin. The [thin prop test](../crates/scrim-anim/tests/thin_prop_contact.rs) isolates that case with a single hinged joint.

```sh
cargo test --locked -p scrim-anim --test thin_prop_contact
```

This runs two headless tests. The full hand study lives outside this repository. The GIFs are original renders made with Scrim at `1171a5b`, each showing three seconds of motion at 20 frames per second.
