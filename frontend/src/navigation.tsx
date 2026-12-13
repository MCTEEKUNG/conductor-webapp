import { Camera, CircleHelp, Clock3, Hand, Mic, Radio, Settings, Volume2 } from 'lucide-react';
import type { Message } from './translation';

export type Screen = 'camera' | 'teach' | 'history' | 'settings';

const screens = [
  { id: 'camera', label: 'กล้อง', icon: Camera },
  { id: 'teach', label: 'สอนท่า', icon: Hand },
  { id: 'history', label: 'ประวัติ', icon: Clock3 },
  { id: 'settings', label: 'ตั้งค่า', icon: Settings },
] as const;

export function BottomNav({ active, onChange }: { active: Screen; onChange: (screen: Screen) => void }) {
  return (
    <nav className="bottom-nav-float" aria-label="เมนูหลัก">
      {screens.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          className={id === active ? 'bottom-nav-item on' : 'bottom-nav-item'}
          aria-current={id === active ? 'page' : undefined}
          onClick={() => onChange(id)}
        >
          <span className="bottom-nav-ico"><Icon aria-hidden="true" /></span>
          {label}
        </button>
      ))}
    </nav>
  );
}

type HistoryProps = {
  messages: Message[];
  onSpeak: (text: string) => void;
  onClear: () => void;
};

export function HistoryScreen({ messages, onSpeak, onClear }: HistoryProps) {
  const confirmed = messages.filter(message => message.status === 'final').reverse();

  return (
    <section className="screen-sheet" aria-labelledby="history-title">
      <div className="sheet-head">
        <h2 className="sheet-title" id="history-title">ประวัติ</h2>
        {confirmed.length > 0 && (
          <button
            type="button"
            className="glass-chip"
            onClick={() => {
              if (window.confirm('ล้างข้อความทั้งหมดในบทสนทนานี้?')) onClear();
            }}
          >
            ล้างประวัติ
          </button>
        )}
      </div>
      {confirmed.length === 0 ? (
        <div className="empty-state">
          <Clock3 aria-hidden="true" />
          <p>ยังไม่มีประวัติ</p>
        </div>
      ) : (
        <ul className="history-list">
          {confirmed.map(message => (
            <li className="history-row" key={message.id}>
              <div className="history-word">
                <b>{message.text}</b>
                <small>{message.who === 'sign' ? 'ภาษามือ' : 'ข้อความ'} · {message.time}</small>
              </div>
              {message.who === 'sign' && (
                <div className="history-actions">
                  <button type="button" aria-label="อ่านออกเสียง" onClick={() => onSpeak(message.text)}>
                    <Volume2 aria-hidden="true" />
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

type SettingsProps = {
  modelAvailable: boolean | null;
  speechAvailable: boolean | null;
  service: string;
  onHelp: () => void;
};

function availability(value: boolean | null) {
  if (value === null) return 'ยังไม่ทราบสถานะ';
  return value ? 'พร้อมใช้งาน' : 'ยังไม่พร้อมใช้งาน';
}

export function SettingsScreen({ modelAvailable, speechAvailable, service, onHelp }: SettingsProps) {
  return (
    <section className="screen-sheet" aria-labelledby="settings-title">
      <div className="sheet-head">
        <h2 className="sheet-title" id="settings-title">ตั้งค่า</h2>
      </div>
      <div className="settings-list">
        <div className="settings-row">
          <Radio aria-hidden="true" />
          <span className="settings-label">การเชื่อมต่อ</span>
          <small>{service}</small>
        </div>
        <div className="settings-row">
          <Hand aria-hidden="true" />
          <span className="settings-label">แปลภาษามือไทย</span>
          <small>{availability(modelAvailable)}</small>
        </div>
        <div className="settings-row">
          <Mic aria-hidden="true" />
          <span className="settings-label">ถอดเสียงภาษาไทย</span>
          <small>{availability(speechAvailable)}</small>
        </div>
        <button type="button" className="settings-row settings-action" onClick={onHelp}>
          <CircleHelp aria-hidden="true" />
          <span className="settings-label">วิธีใช้กล้องและบทสนทนา</span>
        </button>
      </div>
    </section>
  );
}
