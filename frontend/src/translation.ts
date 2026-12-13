export type Status = 'partial' | 'final' | 'unavailable';
export type Message = { id: string; segment?: string; revision?: number; who: 'sign' | 'hearing'; text: string; status: Status; time: string };

// A backend reply may arrive after capture stops or after another session starts.
// Segment identity and a monotonic revision keep results from replacing each other.
export function applyTranslation(messages: Message[], session: string, value: unknown, time: string, id: () => string): Message[] {
  if (!value || typeof value !== 'object') return messages;
  const data = value as Record<string, unknown>;
  if (data.type !== 'translation' || !['partial', 'final', 'unavailable'].includes(data.status as string) ||
      typeof data.segment_id !== 'string' || !Number.isSafeInteger(data.revision) || (data.revision as number) < 0 || typeof data.text !== 'string') return messages;
  if (data.status !== 'unavailable' && !data.text.trim()) return messages;
  const segment = `${session}:${data.segment_id}`;
  const found = messages.find(m => m.segment === segment);
  if (found && ((found.revision ?? -1) >= (data.revision as number) || found.status === 'final')) return messages;
  const entry: Message = { id: found?.id ?? id(), segment, revision: data.revision as number, who: 'sign', text: data.text || 'แปลไม่ได้ กรุณาลองอีกครั้ง', status: data.status as Status, time: found?.time ?? time };
  return found ? messages.map(m => m.id === found.id ? entry : m) : [...messages, entry];
}
