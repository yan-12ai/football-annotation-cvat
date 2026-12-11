# Annotation Guidelines – Football Broadcast Frames

These are the rules every frame in this dataset is labelled by. The aim is that two people labelling the same frame would draw almost the same boxes.

## Classes

| Class | What it is | Max per frame |
|---|---|---|
| `player` | Any outfield player of either team | – |
| `goalkeeper` | A goalkeeper (different kit colour from their team) | 2 |
| `referee` | Main referee and assistant referees (linesmen) | 4 |
| `ball` | The match ball | 1 |

**Do not label:** fans, coaches, substitutes on the bench or warming up, ball boys, photographers, people in advertising boards, or anything inside on-screen graphics (scoreboard, picture-in-picture replays).

## Drawing boxes

1. **Tight boxes.** The box touches the outermost visible pixels of the person – head to feet, including outstretched arms and legs.
2. **No shadows.** A player's shadow on the grass is not part of the box.
3. **Visible part only.** If a player is partly hidden behind another player, box only the part you can see.
4. **Partly hidden players.** Label a person if roughly a third or more of them is visible. If more than half is hidden, tick `occluded_heavily`.
5. **Image edges.** Players cut off by the frame edge are labelled if a third or more is inside the frame. The box stops at the edge.
6. **Tiny players.** Skip people smaller than about 8 px in either direction (far side of a very wide shot). The quality script warns about boxes smaller than this.
7. **Groups.** In a crowded penalty-box scene, still draw one box per person. Overlapping boxes are fine; duplicate boxes on the same person are not.

## The ball

- Box the ball **including its motion-blur streak** if it is blurred, and tick `motion_blur`.
- Label the ball when it is in the air, even if it is over the crowd or the sky.
- **If you can't find the ball, don't guess.** Leave it unlabelled for that frame. A wrong ball box is worse than a missing one.
- There is only ever one ball. The quality script flags a frame with two ball boxes.

## Hard cases

| Situation | Rule |
|---|---|
| Not sure if it's a player or the goalkeeper | Look at the kit colour; goalkeepers wear a different colour from their teammates |
| Assistant referee on the touchline | `referee` |
| Player standing on the touchline ready to come on | Not labelled until he is on the pitch |
| Close-up shot of one player | Label as normal |
| Frame is mostly a graphic, logo or crowd | Remove the frame before uploading it to CVAT |
| Blurry frame from a fast camera pan | Label what you can clearly identify, skip the rest |

## Checking your work

1. After labelling, export from CVAT (COCO 1.0) and run `scripts/validate_annotations.py`.
2. Fix every **ERROR** in CVAT. Look at each **WARN** and fix it if it's a real mistake.
3. Export again and rerun until there are no errors.
4. Run `scripts/visualize.py` and look over the contact sheet for anything the script can't catch (a wrong class, a box that's too loose).
