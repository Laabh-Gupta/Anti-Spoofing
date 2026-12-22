import React, { useEffect, useRef, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import {
  ArrowRight, AudioLines, CircleHelp, FileText, Fingerprint, Image as ImageIcon,
  Info, Link2, LoaderCircle, LockKeyhole, RotateCcw, ScanLine, Type, Upload, X,
} from 'lucide-react';
import { analyze, hosted } from './router';
import './App.css';

const modes = [['file', Upload, 'Upload file'], ['paste', Type, 'Paste text'], ['link', Link2, 'Link']];
const accept = {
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
    {src ? <img src={src} alt="Selection" /> : file.type.startsWith('audio/') ?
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
          'Choose one supported image, voice clip or document.');
      } else if (files[0]) change(files[0]);
    },
  });
  return <>
    <div {...getRootProps({ role: 'button', 'aria-label': 'Choose a file',
      className: 'dropzone' + (isDragActive ? ' dragging' : '') })}>
      <input {...getInputProps()} />
      {file ? <FilePreview key={file.name} file={file} /> : <>
        <div className="file-art" aria-hidden="true">
          <div><ImageIcon /></div><div><FileText /></div><div><AudioLines /></div>
        </div>
        <strong>{isDragActive ? 'Drop to select' : 'Drop a file here'}</strong>
        <span>or <b>browse files</b> on your device</span>
      </>}
    </div>
    <div className="hints"><span>Images, voice clips and documents</span><span>Max 12 MB</span></div>
  </>;
}

function Results({ result, busy }) {
  const panel = useRef(null);
  useEffect(() => {
    if (result && window.matchMedia?.('(max-width: 890px)').matches) {
      panel.current.scrollIntoView({ block: 'nearest' });
    }
  }, [result]);
  const title = !result ? '' : result.verdict === 'inconclusive' ? 'Inconclusive' :
    result.verdict === 'synthetic' ? 'Strong AI signal' : 'Weak AI signal';
  const pct = result && Math.round(result.ai_score * 100);
  return <section ref={panel} className="results" aria-live="polite" aria-label="Analysis result">
    <div className="result-label"><ScanLine size={19} /> Analysis result</div>
    {!result ? <div className={'waiting' + (busy ? ' busy' : '')}>
      <div className="scan" aria-hidden="true">
        <Fingerprint size={140} strokeWidth={0.85} />
        <span /><i /><i /><i /><i />
      </div>
      <h2>{busy ? 'Analyzing content…' : 'Waiting for content'}</h2>
      <p>{busy ? 'The first check can take a little longer while the model loads.' :
        'Add a file, paste text or enter a link to see your result here.'}</p>
    </div> : <div className="report">
      <h2>{title}</h2>
      <p>{result.reason || notes[result.kind]}</p>
      {result.verdict !== 'inconclusive' && <>
        <div className="score"><span>AI signal</span><strong>{pct === 100 ? '>99' : pct === 0 ? '<1' : pct}%</strong></div>
        <div className="meter"><span style={{ width: pct + '%' }} /></div>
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
      setResult(await analyze(mode, file, text, url, controller.signal));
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
      <p className="intro">Check images, voice recordings and text for signs of AI generation.</p>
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
                <input type="url" id="url" placeholder="https://example.com/article" maxLength={2048}
                  value={url} disabled={busy} onChange={e => { setUrl(e.target.value); clear(); }} />
                <p>Use a direct file link or a public article. For web pages, only paragraph text is checked.</p>
              </div>
              <div className="hints"><span>HTTPS only · No sign-in or redirects</span><span>Max 12 MB</span></div>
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
      <h3><FileText />Text</h3><p>Paste text or upload TXT, DOCX or a text-based PDF of up to 50 pages. {notes.text}</p>
      <p className="notice"><Info size={18} />Scores can be wrong. Verify the original source before making a decision about someone’s work.</p>
    </dialog>
  </>;
}

export default App;
