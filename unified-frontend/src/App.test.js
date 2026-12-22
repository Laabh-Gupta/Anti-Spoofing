import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';

const passage = 'A morning walk around the field gave me time to think about a few ways to change the garden design.';
const button = () => screen.getByRole('button', { name: 'Analyze content' });
const originalFetch = global.fetch;
afterEach(() => { global.fetch = originalFetch; });

test('requires input and clears earlier results when editing', async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({
    kind: 'text', verdict: 'inconclusive', ai_score: 0.56, coverage: '20 words', model: 'Test',
    reason: 'Sample is short.', segments: 1,
  }) });
  render(<App />);
  expect(button()).toBeDisabled();
  fireEvent.click(screen.getByText('Paste text'));
  const field = screen.getByLabelText('Text to analyze');
  fireEvent.change(field, { target: { value: passage } });
  fireEvent.click(button());
  expect(await screen.findByText('Inconclusive')).toBeInTheDocument();
  expect(screen.queryByText('56%')).not.toBeInTheDocument();
  expect(global.fetch).toHaveBeenCalledWith('/predict/paste',
    expect.objectContaining({ body: JSON.stringify({ text: passage }) }));
  fireEvent.change(field, { target: { value: 'Short' } });
  expect(screen.queryByText('Inconclusive')).not.toBeInTheDocument();
  expect(button()).toBeDisabled();
});

test('displays link errors and permits correction', async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: false, json: async () => ({ detail: 'Invalid link' }) });
  render(<App />);
  fireEvent.click(screen.getByText('Link'));
  fireEvent.change(screen.getByLabelText('Public link'), { target: { value: 'http://example.com' } });
  fireEvent.click(button());
  expect(await screen.findByRole('alert')).toHaveTextContent('Invalid link');
  expect(button()).toBeEnabled();
});

test('sends the selected file as multipart form data', async () => {
  global.fetch = jest.fn().mockRejectedValue(new TypeError());
  const { container } = render(<App />);
  const file = new File([passage], 'essay.txt', { type: 'text/plain' });
  fireEvent.change(container.querySelector('input[type=file]'), { target: { files: [file] } });
  await waitFor(() => expect(button()).toBeEnabled());
  fireEvent.click(button());
  expect(await screen.findByRole('alert')).toHaveTextContent('Cannot reach the detector');
  expect(global.fetch.mock.calls[0][0]).toEqual('/predict/');
  expect(global.fetch.mock.calls[0][1].body.get('file').name).toBe('essay.txt');
});

test('link selection requests video and presents frames without a fabricated overall score', async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({
    filename: 'media.example.org.mp4', kind: 'video', coverage: '5 s video', audio: null,
    audio_reason: 'No audio track.',
    visual: { model: 'Smaug', coverage: '2 sampled frames', verdict: 'inconclusive',
      samples: [{ seconds: .5, verdict: 'authentic', ai_score: .04 },
        { seconds: 4.5, verdict: 'inconclusive', ai_score: .48 }] },
  }) });
  render(<App />);
  fireEvent.click(screen.getByText('Link'));
  fireEvent.click(screen.getByRole('button', { name: 'Video' }));
  const url = 'https://example.org/story';
  fireEvent.change(screen.getByLabelText('Public link'), { target: { value: url } });
  fireEvent.click(button());
  expect(await screen.findByText('Video analysis')).toBeInTheDocument();
  expect(screen.getByText('No audio track.')).toBeInTheDocument();
  expect(screen.getByText('media.example.org')).toBeInTheDocument();
  expect(screen.getByText('4%')).toBeInTheDocument();
  expect(screen.queryByText('48%')).not.toBeInTheDocument();
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({ url, target: 'video' });
  fireEvent.click(screen.getByRole('button', { name: 'Image' }));
  expect(screen.queryByText('Video analysis')).not.toBeInTheDocument();
});
