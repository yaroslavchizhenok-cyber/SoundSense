import type { MicrophoneMode } from './MicrophoneMonitor'

export type AnalysisActivity = {
  id: number
  source: 'Microphone' | 'Attached file'
  filename: string
  finishedAt: Date
  label: string
  confidence: string | null
  duration: number
}

type SoundActivityProps = {
  mode: MicrophoneMode
  soundDetected: boolean
  lastHeard: string
  analyzing: boolean
  activity: AnalysisActivity[]
}

const timeFormat = new Intl.DateTimeFormat('en', { hour: 'numeric', minute: '2-digit', second: '2-digit' })

export function SoundActivity({ mode, soundDetected, lastHeard, analyzing, activity }: SoundActivityProps) {
  const title = analyzing ? 'Analyzing audio' : mode === 'off' ? 'Recent analyses' : soundDetected ? 'Sound detected' : 'Recording audio'
  const detail = mode === 'off' ? 'Record a clip or analyze an attached file to see the result here.' : soundDetected ? 'Last sound detected at ' + lastHeard : 'The microphone is on.'

  return (
    <aside className="activity-card">
      <div className="activity-title"><div><p className="eyebrow">YOUR SPACE</p><h3>Sound activity</h3></div><span className="activity-spark" aria-hidden="true">✳</span></div>
      <div className="activity-empty" aria-live="polite">
        {activity.length === 0 && <div className="activity-orb" aria-hidden="true"><span>〰</span></div>}
        <strong>{title}</strong>
        {activity.length === 0 ? <p>{analyzing ? 'Waiting for the model result.' : detail}</p> : (
          <ol aria-label="Recent analyses" style={{ display: 'grid', gap: 8, width: '100%', listStyle: 'none', padding: 0, margin: '12px 0 0', textAlign: 'left' }}>
            {activity.map((entry) => (
              <li className="activity-note" key={entry.id}>
                <div style={{ minWidth: 0, overflowWrap: 'anywhere' }}>
                  <strong style={{ textTransform: 'capitalize' }}>{entry.label}</strong>
                  <p>{entry.source}{entry.source === 'Attached file' && ' · ' + entry.filename}</p>
                  <p>{entry.confidence === null ? 'No audible sound' : entry.confidence + ' confidence'} · {entry.duration.toFixed(1)} s</p>
                  <p><time dateTime={entry.finishedAt.toISOString()}>{timeFormat.format(entry.finishedAt)}</time></p>
                </div>
              </li>
            ))}
          </ol>
        )}
      </div>
      <div className="activity-note"><span aria-hidden="true">ⓘ</span><p>Showing up to 4 analyses from this session.</p></div>
    </aside>
  )
}
