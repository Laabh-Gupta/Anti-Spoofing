import React, { useEffect, useRef, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import {
  ArrowRight, AudioLines, CircleHelp, FileText, Fingerprint, Image as ImageIcon,
  Info, Link2, LoaderCircle, LockKeyhole, RotateCcw, ScanLine, Type, Upload, Video, X,
} from 'lucide-react';
import { analyze, hosted } from './router';
import './App.css';

const modes = [['file', Upload, 'Upload file'], ['paste', Type, 'Paste text'], ['link', Link2, 'Link']];
const targets = [['auto', 'Auto'], ['text', 'Text'], ['image', 'Image'], ['voice', 'Audio'], ['video', 'Video']];
const targetNotes = {
  auto: 'Paste a direct file or article URL. For pages with several types of content, choose what to check.',
  text: 'Check article paragraphs or a direct TXT, DOCX or PDF link.',
  image: 'Check a direct image or the first supported image on a static page.',
  voice: 'Check a WAV, MP3 or FLAC link or the first embedded recording. Use speech only.',
  video: 'Check a direct clip or the first embedded video. Use MP4, MOV or WebM up to 60 seconds.',
};
const accept = {
  'video/mp4': ['.mp4', '.m4v'], 'video/webm': ['.webm'], 'video/quicktime': ['.mov'],
  'audio/wav': ['.wav'], 'audio/mpeg': ['.mp3'], 'audio/flac': ['.flac'],
  'image/jpeg': ['.jpg', '.jpeg'], 'image/png': ['.png'],
  'image/webp': ['.webp'], 'image/bmp': ['.bmp'],
  'application/pdf': ['.pdf'], 'text/plain': ['.txt'],
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
};
const notes = {
  image: 'Edits, compression and unfamiliar generators can affect this score. The detector cannot verify events in a photo.',
  text: 'Trained on English question-and-answer pairs. Other writing styles and newer generators can mislead it.',
  voice: 'Designed for speech. This model misses many re-recorded fakes. Check the original audio when available.',
};

function FilePreview({ file }) {
  const [src, setSrc] = useState('');
  useEffect(() => {
    if (!file.type.startsWith('image/')) return;
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return <>
    {src ? <img src={src} alt="Selection" /> : file.type.startsWith('video/') ?
      <Video size={46} /> : file.type.startsWith('audio/') ?
      <AudioLines size={46} /> : <FileText size={46} />}
    <strong className="filename">{file.name}</strong>
    <span>{Math.max(1, Math.round(file.size / 1024)).toLocaleString()} KB · Click to replace</span>
  </>;
}

function FileArea({ file, change, busy }) {
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    multiple: false, disabled: busy, accept, maxSize: 12 * 1024 ** 2,
    onDrop: (files, rejected) => {
      if (rejected.length) {
        const code = rejected[0].errors[0].code;
        change(null, code === 'file-too-large' ? 'Choose a file up to 12 MB.' :
          'Choose one supported image, audio file, video or document.');
      } else if (files[0]) change(files[0]);
    },
  });
  return <>
    <div {...getRootProps({ role: 'button', 'aria-label': 'Choose a file',
      className: 'dropzone' + (isDragActive ? ' dragging' : '') })}>
      <input {...getInputProps()} />
      {file ? <FilePreview key={file.name} file={file} /> : <>
        <div className="file-art" aria-hidden="true">
          <div><ImageIcon /></div><div><FileText /></div><div><Video /></div>
        </div>
        <strong>{isDragActive ? 'Drop to select' : 'Drop a file here'}</strong>
        <span>or <b>browse files</b> on your device</span>
      </>}
    </div>
    <div className="hints"><span>Images, audio, documents and videos up to 60 s</span><span>Max 12 MB</span></div>
  </>;
}

function signalLabel(result) {
  if (result.verdict === 'inconclusive') return 'Inconclusive';
  return result.verdict === 'synthetic' ? 'Strong AI signal' : 'Weak AI signal';
}

function percent(score) {
  const pct = Math.round(score * 100);
  return (pct === 100 ? '>99' : pct === 0 ? '<1' : pct) + '%';
}

function VideoReport({ result }) {
  const { visual, audio, audio_reason: reason } = result;
  return <div className="report video-report">
    <h2>Video analysis</h2>
    <p>{result.coverage} · {visual.coverage}</p>
    <div className="track"><Video size={17} /> Frames <strong>{signalLabel(visual)}</strong></div>
    <ol className="frames" aria-label="Sampled frames">
      {visual.samples.map((frame, i) => <li key={i} data-verdict={frame.verdict}>
        <span>{frame.seconds.toFixed(1)} s</span>
        <strong>{frame.verdict === 'inconclusive' ? 'Unsure' : percent(frame.ai_score)}</strong>
      </li>)}
    </ol>
    <p className="caption">{visual.model} · AI signal by timestamp</p>
    {visual.reason && <p>{visual.reason}</p>}
    <div className="track"><AudioLines size={17} /> Speech <strong>{audio ? signalLabel(audio) : 'Not scored'}</strong></div>
    {audio ? <>
      <p>{audio.reason || percent(audio.ai_score) + ' AI signal'} · {audio.coverage}</p>
      <p className="caption">{audio.model} · Ignore this score for music or non-speech audio.</p>
    </> : <p>{reason}</p>}
    <p className="limits">These checks can miss brief edits and lip-sync changes. Neither verifies the entire video.</p>
  </div>;
}

function Results({ result, busy }) {
  const panel = useRef(null);
  useEffect(() => {
    if (result && window.matchMedia?.('(max-width: 890px)').matches) {
      panel.current.scrollIntoView({ block: 'nearest' });
    }
  }, [result]);
  return <section ref={panel} className="results" aria-live="polite" aria-label="Analysis result">
    <div className="result-label"><ScanLine size={19} /> Analysis result
      {result && <span>{targets.find(([key]) => key === result.kind)?.[1]}</span>}
    </div>
    {result?.sourceHost && <p className="source-host">{result.sourceHost}</p>}
    {!result ? <div className={'waiting' + (busy ? ' busy' : '')}>
      <div className="scan" aria-hidden="true">
        <Fingerprint size={140} strokeWidth={0.85} />
        <span /><i /><i /><i /><i />
      </div>
      <h2>{busy ? 'Analyzing content…' : 'Waiting for content'}</h2>
      <p>{busy ? 'Video checks and first requests may take a minute or two.' :
        'Add a file, paste text or enter a link to see your result here.'}</p>
    </div> : result.kind === 'video' ? <VideoReport result={result} /> : <div className="report">
      <h2>{signalLabel(result)}</h2>
      <p>{result.reason || notes[result.kind]}</p>
      {result.verdict !== 'inconclusive' && <>
        <div className="score"><span>AI signal</span><strong>{percent(result.ai_score)}</strong></div>
        <div className="meter"><span style={{ width: result.ai_score * 100 + '%' }} /></div>
        <p className="caption">A model score cannot prove who made the content.</p>
      </>}
      <dl>
        <div><dt>Analyzed</dt><dd>{result.coverage}</dd></div>
        {result.segments > 1 && <div><dt>Sections</dt><dd>{result.segments}</dd></div>}
        <div><dt>Model</dt><dd>{result.model}</dd></div>
      </dl>
    </div>}
  </section>;
}

function App() {
  const [mode, setMode] = useState('file');
  const [file, setFile] = useState(null);
  const [text, setText] = useState('');
  const [url, setUrl] = useState('');
  const [target, setTarget] = useState('auto');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const dialog = useRef(null);
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const ready = mode === 'file' ? !!file : mode === 'paste' ? words >= 20 : !!url.trim();
  const clear = (message = '') => { setResult(null); setError(message); };
  const reset = () => { clear(); setFile(null); setText(''); setUrl(''); };

  async function submit(event) {
    event.preventDefault();
    if (!ready || busy) return;
    clear();
    setBusy(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), hosted ? 180000 : 90000);
    try {
      const response = await analyze(mode, file, text, url, controller.signal, target);
      setResult(mode === 'link' ? { ...response, sourceHost: response.filename?.replace(/\.[^.]+$/, '') } : response);
    } catch (err) {
      setError(err.name === 'AbortError' ? 'Analysis timed out. Try a smaller input.' :
        err instanceof TypeError || err instanceof SyntaxError ? 'Cannot reach the detector. Try again later.' : err.message);
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }

  return <>
    <header><div className="wrap nav">
      <div className="brand"><span><Fingerprint size={27} /></span>Trace</div>
      <button className="help" onClick={() => dialog.current.showModal()}><CircleHelp size={18} />How it works</button>
    </div></header>
    <main className="wrap">
      <h1>AI content detector</h1>
      <p className="intro">Check text, images, voice recordings and videos for signs of AI generation.</p>
      <div className="workspace">
        <form onSubmit={submit}>
          <div className="modes" role="group" aria-label="Content source">
            {modes.map(([key, Icon, label]) => <button type="button" key={key} aria-pressed={key === mode}
              disabled={busy} onClick={() => { if (key !== mode) { clear(); setMode(key); } }}>
              <Icon size={18} />{label}
            </button>)}
          </div>
          {mode === 'file' ? <FileArea file={file} busy={busy} change={(f, msg) => { setFile(f); clear(msg); }} /> :
            mode === 'paste' ? <>
              <textarea aria-label="Text to analyze" placeholder="Paste English text here…" value={text}
                maxLength={40000} disabled={busy} onChange={e => { setText(e.target.value); clear(); }} />
              <div className="hints"><span>20 words minimum · 50+ recommended</span><span>{words} words</span></div>
            </> : <>
              <div className="link-box">
                <label htmlFor="url">Public link</label>
                <input type="url" id="url" placeholder="https://example.com/…" maxLength={2048}
                  value={url} disabled={busy} onChange={e => { setUrl(e.target.value); clear(); }} />
                <div className="targets" role="group" aria-label="Content to check">
                  {targets.map(([key, label]) => <button key={key} type="button" aria-pressed={target === key}
                    disabled={busy} onClick={() => { setTarget(key); clear(); }}>{label}</button>)}
                </div>
                <p>{targetNotes[target]}</p>
              </div>
              <div className="hints"><span>Public HTTPS · No sign-in or streaming</span><span>Max 12 MB</span></div>
            </>}
          {error && <div className="error" role="alert">{error}</div>}
          {result ? <button className="action" type="button" onClick={reset}><RotateCcw size={18} /> Check another</button> :
            <button className="action" disabled={!ready || busy} type="submit">
              {busy ? <>Analyzing <LoaderCircle className="spin" size={20} /></> : <>Analyze content <ArrowRight size={19} /></>}
            </button>}
        </form>
        <Results result={result} busy={busy} />
      </div>
      <footer>{hosted ? <><Info size={15} />{mode === 'link' ? 'Hugging Face contacts the linked site. Use public links only.' :
        'Processed on a public Hugging Face Space. Avoid sensitive material.'}</> :
        <><LockKeyhole size={15} />{mode === 'link' ? 'The detector contacts the linked site. Analysis runs locally.' :
        'Analysis runs locally. The server keeps no upload history.'}</>}</footer>
    </main>
    <dialog ref={dialog} aria-labelledby="guide">
      <button className="close" onClick={() => dialog.current.close()} aria-label="Close"><X size={20} /></button>
      <h2 id="guide">How it works</h2>
      <p>Choose one input and select Analyze content. A separate model checks each type of content.</p>
      {hosted && <p>This demo shares a free GPU queue. Checks may take a few minutes. Use the local version for private files.</p>}
      <h3><ImageIcon />Images</h3><p>JPG, PNG, WebP or BMP · 32 px minimum per side, up to 48 MP. {notes.image}</p>
      <h3><AudioLines />Voice</h3><p>WAV, MP3 or FLAC · 1 second to 3 minutes. {notes.voice}</p>
      <h3><Video />Video</h3><p>MP4, MOV or WebM · Up to 60 seconds and 1080p. We sample up to five frames and check the first audio track separately. The audio model is designed for speech.</p>
      <h3><FileText />Text</h3><p>Paste text or upload TXT, DOCX or a text-based PDF of up to 50 pages. {notes.text}</p>
      <h3><Link2 />Links</h3><p>Auto checks a direct file or article text first. Select Image, Audio or Video to check one embedded item. For a specific item, paste its direct link. Sign-in pages and streaming players are unsupported.</p>
      <p className="notice"><Info size={18} />Scores can be wrong. Verify the original source before making a decision about someone’s work.</p>
    </dialog>
  </>;
}

export default App;
