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
