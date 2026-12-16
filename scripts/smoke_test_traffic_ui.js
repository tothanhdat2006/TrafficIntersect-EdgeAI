/* Run: node --test scripts/smoke_test_traffic_ui.js */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { TrailHistory } = require('../web/assets/visualization.js');

function frame(index, extra = {}) {
  return { action: 'replay_frame', recording: 'run-a', record_index: index, frame_id: index,
    timestamp_ms: index * 100, track_epoch: 0,
    image_tracks: [{ id: 7, class: 'car', pos: [.1 + index * .001, .3] }],
    map_tracks: [{ id: 7, class: 'car', pos: [index * .2, 0] }], ...extra };
}

test('sequential observations retain a short path, duplicate config frames do not add samples', () => {
  const history = new TrailHistory();
  history.update(frame(0)); history.update(frame(1));
  assert.equal(history.current[0].image.length, 2);
  assert.equal(history.update(frame(1)).fresh, false);
  assert.equal(history.current[0].image.length, 2);
  for (let i = 2; i < 100; i++) history.update(frame(i));
  assert.ok(history.current[0].image.length <= 30);
  assert.ok(history.current[0].image.every(point => point.time >= 7400));
});

for (const [label, next] of [
  ['seek forward', frame(30)], ['seek backward', frame(0)],
  ['recording change', frame(2, {recording:'run-b'})],
  ['tracker reset', frame(2, {track_epoch:1})],
]) test(`${label} clears the previous path`, () => {
  const history = new TrailHistory(); history.update(frame(0)); history.update(frame(1));
  assert.equal(history.update(next).discontinuity, true);
  assert.equal(history.current[0].image.length, 1);
});

test('large coordinate jumps do not connect different positions with a false line', () => {
  const history = new TrailHistory(); history.update(frame(0)); history.update(frame(1));
  history.update(frame(2, {image_tracks:[{id:7,class:'car',pos:[.9,.9]}], map_tracks:[{id:7,class:'car',pos:[80,80]}]}));
  assert.equal(history.current[0].image.length, 1);
  assert.equal(history.current[0].ground.length, 1);
});

test('invisible tracks are absent from the rendered list and expire from memory', () => {
  const history = new TrailHistory(); history.update(frame(0));
  for (let i = 1; i <= 8; i++) history.update(frame(i, {image_tracks:[],map_tracks:[]}));
  assert.equal(history.current.length, 0); assert.equal(history.tracks.size, 0);
});
