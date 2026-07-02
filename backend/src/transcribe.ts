import * as fs from 'node:fs/promises'
import * as os from 'node:os'
import * as path from 'node:path'
import * as crypto from 'node:crypto'
import { spawn } from 'node:child_process'
import type { Request, Response } from 'express'
import OpenAI from 'openai'
import { toFile } from 'openai/uploads'
import type { RuntimeConfig } from './config.ts'

// POST /api/transcribe. Accepts `audio/wav` or `audio/pcm` (raw 16 kHz s16le
// mono — the glasses format). Raw PCM gets a 44-byte RIFF header prepended
// so Whisper accepts it without an ffmpeg hop.
//
// Two STT providers, selected by cfg.sttProvider:
//   'local'  (default) — spawns whisper.cpp (`whisper-cli`). Free, offline,
//                        no API key. Model path / language come from config.
//   'openai'           — original Whisper API path. Requires OPENAI_API_KEY.

const SAMPLE_RATE = 16_000
const CHANNELS = 1
const BITS_PER_SAMPLE = 16
const LOCAL_STT_TIMEOUT_MS = 60_000

let clientSingleton: OpenAI | null = null
function client(): OpenAI {
  if (clientSingleton) return clientSingleton
  const key = process.env.OPENAI_API_KEY
  if (!key) throw new Error('OPENAI_API_KEY is not set')
  clientSingleton = new OpenAI({ apiKey: key })
  return clientSingleton
}

export function pcmToWav(
  pcm: Buffer,
  sampleRate = SAMPLE_RATE,
  channels = CHANNELS,
  bitsPerSample = BITS_PER_SAMPLE,
): Buffer {
  const byteRate = (sampleRate * channels * bitsPerSample) / 8
  const blockAlign = (channels * bitsPerSample) / 8
  const dataSize = pcm.length
  const chunkSize = 36 + dataSize

  const header = Buffer.alloc(44)
  header.write('RIFF', 0)
  header.writeUInt32LE(chunkSize, 4)
  header.write('WAVE', 8)
  header.write('fmt ', 12)
  header.writeUInt32LE(16, 16) // subchunk1 size
  header.writeUInt16LE(1, 20)  // PCM
  header.writeUInt16LE(channels, 22)
  header.writeUInt32LE(sampleRate, 24)
  header.writeUInt32LE(byteRate, 28)
  header.writeUInt16LE(blockAlign, 32)
  header.writeUInt16LE(bitsPerSample, 34)
  header.write('data', 36)
  header.writeUInt32LE(dataSize, 40)

  return Buffer.concat([header, pcm])
}

// --- local provider (whisper.cpp) --------------------------------------------

async function transcribeLocal(cfg: RuntimeConfig, wavBuffer: Buffer): Promise<string> {
  const binary = cfg.whisperBinary ?? 'whisper-cli'
  const model = cfg.whisperModelPath
  if (!model) throw new Error('whisperModelPath is not configured')
  await fs.access(model).catch(() => {
    throw new Error(`whisper model not found: ${model}`)
  })

  const tmpPath = path.join(os.tmpdir(), `cc-g2-${crypto.randomUUID()}.wav`)
  await fs.writeFile(tmpPath, wavBuffer)
  try {
    return await new Promise<string>((resolve, reject) => {
      const args = [
        '-m', model,
        '-l', cfg.sttLanguage ?? 'ja',
        '-f', tmpPath,
        '--no-timestamps',
        '--no-prints',
      ]
      const proc = spawn(binary, args, { stdio: ['ignore', 'pipe', 'pipe'] })
      let stdout = ''
      let stderr = ''
      const timer = setTimeout(() => {
        proc.kill('SIGKILL')
        reject(new Error(`whisper-cli timed out after ${LOCAL_STT_TIMEOUT_MS}ms`))
      }, LOCAL_STT_TIMEOUT_MS)

      proc.stdout.on('data', (d: Buffer) => { stdout += d.toString() })
      proc.stderr.on('data', (d: Buffer) => { stderr += d.toString() })
      proc.on('error', (err) => {
        clearTimeout(timer)
        reject(err)
      })
      proc.on('close', (code) => {
        clearTimeout(timer)
        if (code !== 0) {
          reject(new Error(`whisper-cli exited ${code}: ${stderr.slice(-400)}`))
          return
        }
        resolve(stdout.trim())
      })
    })
  } finally {
    await fs.unlink(tmpPath).catch(() => { /* best effort */ })
  }
}

// --- openai provider (original path, kept as a fallback) ---------------------

async function transcribeOpenai(cfg: RuntimeConfig, wavBuffer: Buffer): Promise<string> {
  const file = await toFile(wavBuffer, 'audio.wav', { type: 'audio/wav' })
  const result = await client().audio.transcriptions.create({
    file,
    model: 'whisper-1',
    language: cfg.sttLanguage ?? 'en',
    response_format: 'json',
  })
  return result.text.trim()
}

// --- handler ------------------------------------------------------------------

export function makeTranscribeHandler(cfg: RuntimeConfig) {
  return async function transcribeHandler(req: Request, res: Response): Promise<void> {
    const body = req.body
    if (!Buffer.isBuffer(body) || body.length === 0) {
      res.status(400).json({ error: 'empty audio body' })
      return
    }

    const contentType = (req.header('content-type') ?? '').toLowerCase().split(';')[0]!.trim()
    let wavBuffer: Buffer
    if (contentType === 'audio/wav' || contentType === 'audio/wave' || contentType === 'audio/x-wav') {
      wavBuffer = body
    } else if (contentType === 'audio/pcm' || contentType === 'application/octet-stream' || contentType === '') {
      // Glasses mic audio is raw PCM. Wrap in a WAV header.
      wavBuffer = pcmToWav(body)
    } else {
      res.status(400).json({ error: `unsupported content-type: ${contentType}` })
      return
    }

    const provider = cfg.sttProvider ?? 'local'
    try {
      const text = provider === 'openai'
        ? await transcribeOpenai(cfg, wavBuffer)
        : await transcribeLocal(cfg, wavBuffer)
      res.json({ text })
    } catch (err) {
      console.error(`[transcribe] ${provider} error:`, err)
      res.status(502).json({ error: 'transcription_failed', provider })
    }
  }
}
