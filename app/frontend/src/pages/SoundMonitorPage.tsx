import { useEffect, useRef, useState } from 'react'
import { Badge } from '../components/ui/badge'
import { MonitorFace } from '../components/MonitorFace'
import { SoundActivity, type AnalysisActivity } from '../components/SoundActivity'
import type { MicrophoneMode } from '../components/MicrophoneMonitor'
import { analyzeAudio } from '../lib/api'

const recordingFormats = [
  { mimeType: 'audio/webm', extension: 'webm' },
  { mimeType: 'audio/ogg', extension: 'ogg' },
  { mimeType: 'audio/mp4', extension: 'm4a' },
]
const recordingLimitMs = 30_000
const percentage = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 3 })
const waveformBarCount = 40

type Prediction = Awaited<ReturnType<typeof analyzeAudio>>

export function SoundMonitorPage() {
  const [mode, setMode] = useState<MicrophoneMode>('off')
  const [barHeights, setBarHeights] = useState<number[]>([])
  const [soundDetected, setSoundDetected] = useState(false)
  const [selectedAudio, setSelectedAudio] = useState<File | null>(null)
  const [analysisResult, setAnalysisResult] = useState<Prediction | null>(null)
  const [activity, setActivity] = useState<AnalysisActivity[]>([])
  const [error, setError] = useState('')
  const [analyzing, setAnalyzing] = useState(false)
  const [openingMic, setOpeningMic] = useState(false)
  const [lastHeard, setLastHeard] = useState('No sound detected yet')
  const streamRef = useRef<MediaStream | null>(null)
  const contextRef = useRef<AudioContext | null>(null)
  const frameRef = useRef<number | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const recordingTimer = useRef<number | undefined>(undefined)
  const micRequest = useRef<AbortController | null>(null)
  const lastSoundRef = useRef(0)
  const soundDetectedRef = useRef(false)
  const uploadRef = useRef<AbortController | null>(null)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const microphoneClip = useRef<File | null>(null)
  const activityId = useRef(0)

  const startAnalysis = async (file: File) => {
    if (uploadRef.current) return
    const controller = new AbortController()
    uploadRef.current = controller
    setError('')
    setAnalyzing(true)
    try {
      const result = await analyzeAudio(file, controller.signal)
      if (controller.signal.aborted) return
      setAnalysisResult(result)
      const entry: AnalysisActivity = {
        id: ++activityId.current,
        source: file === microphoneClip.current ? 'Microphone' : 'Attached file',
        filename: file.name,
        finishedAt: new Date(),
        label: result.label.replaceAll('_', ' '),
        confidence: result.windows.every((window) => window.silent) ? null : percentage.format(result.confidence),
        duration: result.duration_seconds,
      }
      setActivity((previous) => [entry, ...previous].slice(0, 4))
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Audio analysis failed.')
    } finally {
      if (uploadRef.current === controller) {
        uploadRef.current = null
        setAnalyzing(false)
      }
    }
  }

  const resetAnalysis = () => {
    uploadRef.current?.abort()
    uploadRef.current = null
    setAnalysisResult(null)
    microphoneClip.current = null
    setError('')
    setSelectedAudio(null)
    setAnalyzing(false)
  }

  const releaseMicrophone = () => {
    window.clearTimeout(recordingTimer.current)
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current)
    frameRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    const context = contextRef.current
    contextRef.current = null
    if (context && context.state !== 'closed') void context.close()
    soundDetectedRef.current = false
    setSoundDetected(false)
    setBarHeights([])
    setMode('off')
  }

  const startRecording = async () => {
    if (micRequest.current || recorderRef.current || uploadRef.current) return
    setError('')
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Microphone recording is not available in this browser.')
      return
    }
    const format = recordingFormats.find(({ mimeType }) => MediaRecorder.isTypeSupported(mimeType))
    if (!format) {
      setError('This browser cannot record in an audio format SoundSense supports.')
      return
    }
    const request = new AbortController()
    micRequest.current = request
    setOpeningMic(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })
      if (request.signal.aborted) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream
      const context = new AudioContext()
      contextRef.current = context
      const source = context.createMediaStreamSource(stream)
      const analyser = context.createAnalyser()
      analyser.fftSize = 4096
      source.connect(analyser)
      const samples = new Float32Array(analyser.fftSize)
      const recorder = new MediaRecorder(stream, { mimeType: format.mimeType })
      const chunks: Blob[] = []
      recorderRef.current = recorder
      recorder.ondataavailable = ({ data }) => { if (data.size > 0) chunks.push(data) }
      recorder.onerror = () => {
        if (recorderRef.current !== recorder) return
        recorderRef.current = null
        releaseMicrophone()
        setError('Microphone recording was interrupted. Try again.')
      }
      recorder.onstop = () => {
        if (recorderRef.current !== recorder) return
        recorderRef.current = null
        releaseMicrophone()
        if (chunks.length === 0) {
          setError('No audio was captured. Record for a few seconds and try again.')
          return
        }
        const file = new File(chunks, 'microphone.' + format.extension, { type: recorder.mimeType || format.mimeType })
        setSelectedAudio(file)
        microphoneClip.current = file
        void startAnalysis(file)
      }
      recorder.start()
      resetAnalysis()
      lastSoundRef.current = Date.now()
      setMode('listening')
      recordingTimer.current = window.setTimeout(() => {
        if (recorder.state === 'recording') recorder.stop()
      }, recordingLimitMs)
      let lastMeterFrame = -Infinity
      const monitor = (time: number) => {
        frameRef.current = requestAnimationFrame(monitor)
        if (time - lastMeterFrame < 45) return
        lastMeterFrame = time
        analyser.getFloatTimeDomainData(samples)
        let totalPower = 0
        const heights = Array.from({ length: waveformBarCount }, (_, index) => {
          const start = Math.floor(index * samples.length / waveformBarCount)
          const end = Math.floor((index + 1) * samples.length / waveformBarCount)
          let power = 0
          for (let sample = start; sample < end; sample++) {
            power += samples[sample] ** 2
          }
          totalPower += power
          const rms = Math.sqrt(power / (end - start))
          const level = rms / (rms + 0.008)
          const phase = index * 0.78 - time / 210 + 0.35 * Math.sin(index * 0.41)
          const peak = Math.abs(Math.sin(phase)) ** 1.7
          const amplitude = 12 + 48 * level
          return 7 + amplitude * (0.14 + 0.86 * peak)
        })
        setBarHeights(heights)
        const decibels = 10 * Math.log10(Math.max(totalPower / samples.length, 1e-8))
        const now = Date.now()
        if (decibels >= -60) {
          lastSoundRef.current = now
          if (!soundDetectedRef.current) {
            soundDetectedRef.current = true
            setSoundDetected(true)
            setLastHeard(new Intl.DateTimeFormat('en', { hour: 'numeric', minute: '2-digit' }).format(now))
          }
          setMode('listening')
        } else if (now - lastSoundRef.current > 1800) {
          soundDetectedRef.current = false
          setSoundDetected(false)
          setMode('waiting')
        }
      }
      frameRef.current = requestAnimationFrame(monitor)
    } catch (reason) {
      if (request.signal.aborted) return
      recorderRef.current = null
      releaseMicrophone()
      setError(reason instanceof DOMException && reason.name === 'NotAllowedError'
        ? 'Microphone permission was denied.' : 'The microphone could not start recording.')
    } finally {
      if (micRequest.current === request) {
        micRequest.current = null
        setOpeningMic(false)
      }
    }
  }

  const toggleMicrophone = () => {
    const recorder = recorderRef.current
    if (recorder?.state === 'recording') recorder.stop()
    else if (!recorder) void startRecording()
  }

  useEffect(() => () => {
    micRequest.current?.abort()
    uploadRef.current?.abort()
    window.clearTimeout(recordingTimer.current)
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current)
    const recorder = recorderRef.current
    recorderRef.current = null
    if (recorder?.state === 'recording') recorder.stop()
    streamRef.current?.getTracks().forEach((track) => track.stop())
    if (contextRef.current && contextRef.current.state !== 'closed') void contextRef.current.close()
  }, [])

  useEffect(() => {
    const dialog = dialogRef.current
    if (analysisResult && dialog && !dialog.open) dialog.showModal()
  }, [analysisResult])

  const status = openingMic ? 'Opening microphone' : mode === 'off' ? 'Microphone off' : 'Recording audio'
  const detail = mode === 'off' ? 'Tap the character to record up to 30 seconds.' : 'Tap the character again to stop and analyze, or wait for the 30-second limit.'
  const silent = analysisResult?.windows.every((window) => window.silent)
  const resultLabel = analysisResult?.label.replaceAll('_', ' ')
  const resultConfidence = analysisResult && percentage.format(analysisResult.confidence)

  return <>
    <section className={'monitor-card mode-' + mode} aria-label="Sound monitor">
      <div className="monitor-heading">
        <div><Badge className={'status-badge badge-' + mode}><span className="status-dot"/>{status}</Badge><h2>Be here.<br/><span>We'll listen.</span></h2><p className="monitor-detail">{detail}</p></div>
        <div className="live-indicator"><span/>{mode === 'off' ? 'MONITOR OFF' : 'RECORDING'}</div>
      </div>
      <div className={'mascot-stage stage-' + mode}>
        <div className="wave-rings"><i/><i/><i/></div>
        <button className="mascot-button" onClick={toggleMicrophone} disabled={openingMic || analyzing} aria-label={mode === 'off' ? 'Start microphone recording' : 'Stop recording and analyze'} aria-pressed={mode !== 'off'}><MonitorFace mode={mode}/></button>
        <div className={'sound-pill' + (soundDetected ? ' sound-pill-active' : '')}><span className="sound-pill-dot"/>{analyzing ? 'Analyzing audio' : mode === 'off' ? 'Ready when you are' : soundDetected ? 'Sound detected' : 'Recording your space'}</div>
      </div>
      <div className="waveform-panel">
        <div className="waveform-head">
          <div><span className="waveform-kicker">SOUND ACTIVITY</span><strong>{mode === 'off' ? 'Your soundscape' : soundDetected ? 'Sound detected' : mode === 'waiting' ? 'Quiet moment' : 'Listening now'}</strong></div>
          <span className="waveform-time">{mode === 'off' ? '-' : 'LIVE'}</span>
        </div>
        <div className={'waveform-bars' + (mode === 'off' ? ' bars-off' : mode === 'waiting' ? ' bars-waiting' : '')} aria-label="Live sound level visualization">
          {Array.from({ length: waveformBarCount }, (_, index) => {
            const idleHeight = 7 + Math.abs(Math.sin(index * 0.72)) * 8
            const barHeight = mode === 'off' ? idleHeight : barHeights[index] ?? 7
            return <span key={index} style={{ height: barHeight }} />
          })}
        </div>
        <div className="waveform-foot">
          <span>QUIET</span>
          <span aria-live="polite">
            {mode !== 'off' || openingMic ? 'Microphone clip will be sent for analysis'
              : analysisResult ? <><button type="button" className="waveform-time" onClick={() => dialogRef.current?.showModal()}>View result</button> <button type="button" className="waveform-time" onClick={resetAnalysis}>Try again</button></>
              : selectedAudio ? <><span className="attached-file-name">{selectedAudio.name}</span> <button type="button" className="waveform-time" disabled={analyzing} onClick={() => void startAnalysis(selectedAudio)}>{analyzing ? 'Analyzing...' : 'Analyze'}</button> <button type="button" className="waveform-time" onClick={resetAnalysis}>{analyzing ? 'Cancel' : 'Remove'}</button></>
              : <>Live input level &middot; <label className="waveform-time" htmlFor="audio-file">+ Attach audio</label><input id="audio-file" type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac,.webm,.aac,.opus" hidden onChange={(event) => { setError(''); setSelectedAudio(event.currentTarget.files?.[0] ?? null) }} /></>}
          </span>
          <span>LOUD</span>
        </div>
      </div>
      {error && <p className="error-message" role="alert">{error}</p>}
    </section>
    <SoundActivity mode={mode} soundDetected={soundDetected} lastHeard={lastHeard} analyzing={analyzing} activity={activity} />
    <dialog ref={dialogRef} aria-labelledby="prediction-title" style={{ width: 'min(24rem, calc(100% - 2rem))', margin: 'auto', padding: '2rem', border: '1px solid #cfe7d8', borderRadius: '24px', background: '#fefefe', color: '#193b32', textAlign: 'center', boxShadow: '0 18px 52px #193b3233' }}>
      {analysisResult && <>
        <p className="eyebrow">ANALYSIS RESULT</p>
        <h2 id="prediction-title" style={{ margin: '0.5rem 0', fontSize: '1.75rem', textTransform: 'capitalize' }}>{resultLabel}</h2>
        {silent ? <p>No audible sound detected.</p> : <>
          <p style={{ margin: '1rem 0 0', fontSize: (resultConfidence?.length ?? 0) > 10 ? 'clamp(1.1rem, 4vw, 1.65rem)' : '3rem', fontWeight: 800, color: '#026431', overflowWrap: 'anywhere' }}>{resultConfidence}</p>
          <p style={{ marginTop: 0 }}>Model confidence</p>
        </>}
        <p style={{ fontSize: '0.875rem' }}>{analysisResult.duration_seconds.toFixed(1)} seconds analyzed</p>
        <form method="dialog" className="waveform-foot"><span /><span><button className="waveform-time">Close</button></span><span /></form>
      </>}
    </dialog>
  </>
}
