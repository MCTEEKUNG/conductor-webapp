import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { applyTranslation, type Message } from '../src/translation.ts';

const response = (revision: number, status: string, text: string) =>
  ({ type: 'translation', segment_id: '1', revision, status, text });
const apply = (messages: Message[], value: unknown, session = 'session-a') =>
  applyTranslation(messages, session, value, '12:00', () => `id-${session}`);

test('partial text is revised in place, then confirmed without reverting', () => {
  const partial = apply([], response(1, 'partial', 'ร่าง'));
  const updated = apply(partial, response(2, 'partial', 'ร่างใหม่'));
  assert.equal(updated.length, 1);
  assert.equal(updated[0].text, 'ร่างใหม่');
  assert.strictEqual(apply(updated, response(1, 'partial', 'เก่า')), updated);
  const final = apply(updated, response(3, 'final', 'ยืนยัน'));
  assert.equal(final[0].status, 'final');
  assert.strictEqual(apply(final, response(4, 'partial', 'เก่ามาทีหลัง')), final);
});

test('unavailable result replaces a draft and stays separate across sessions', () => {
  const partial = apply([], response(1, 'partial', 'ร่าง'));
  const unavailable = apply(partial, response(2, 'unavailable', ''));
  assert.equal(unavailable[0].status, 'unavailable');
  assert.equal(unavailable[0].text, 'แปลไม่ได้ กรุณาลองอีกครั้ง');
  const next = apply(unavailable, response(1, 'final', 'อีกช่วง'), 'session-b');
  assert.equal(next.length, 2);
  assert.equal(next[0].status, 'unavailable');
});

test('malformed revisions and event types are ignored', () => {
  const messages: Message[] = [];
  assert.strictEqual(apply(messages, { ...response(1, 'final', 'x'), revision: -1 }), messages);
  assert.strictEqual(apply(messages, { ...response(1, 'final', 'x'), revision: '1' }), messages);
  assert.strictEqual(apply(messages, { ...response(1, 'final', 'x'), text: null }), messages);
  assert.strictEqual(apply(messages, response(1, 'final', '   ')), messages);
  assert.strictEqual(apply(messages, { ...response(1, 'final', 'x'), type: 'frame' }), messages);
});
