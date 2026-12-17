/**
 * Alibaba Cloud Model Studio (DashScope) image generation for DeepSeek Harness.
 *
 * Registers the `generate_image` tool. The API key is resolved from the DSH
 * credential store on every call, so a rotated key takes effect immediately.
 */
import { randomBytes } from 'node:crypto'
import { mkdir, writeFile } from 'node:fs/promises'
import { basename, isAbsolute, join, resolve } from 'node:path'

export const name = 'aliyun-image-generation'
export const inject = ['tools', 'credentials', 'attachments', 'workingDirectory']

const DEFAULT_API_KEY_REF = 'DASHSCOPE_API_KEY'
const DEFAULT_MODEL = 'qwen-image-3.0-pro'
const DEFAULT_BASE_URL = 'https://dashscope.aliyuncs.com'
const GENERATION_PATH = '/api/v1/services/aigc/multimodal-generation/generation'
const DEFAULT_OUTPUT_DIR = 'generated_images'
const REQUEST_TIMEOUT_MS = 300_000
const MAX_IMAGES = 6
const MIN_PIXELS = 512 * 512
const MAX_PIXELS = 2048 * 2048
const IMAGE_MEDIA_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/gif']

class ToolArgumentError extends Error {
  constructor(message) {
    super(`invalid arguments: ${message}`)
    this.name = 'ToolArgumentError'
    this.code = 'INVALID_ARGS'
  }
}

function readString(value, fallback) {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : fallback
}

function resolveSettings(config) {
  const raw = config !== null && typeof config === 'object' ? config : {}
  const baseURL = readString(raw.baseURL, DEFAULT_BASE_URL).replace(/\/+$/u, '')
  let parsed
  try {
    parsed = new URL(baseURL)
  } catch {
    throw new Error('aliyun-image-generation: config.baseURL must be a valid URL')
  }
  if (parsed.protocol !== 'https:') {
    throw new Error('aliyun-image-generation: config.baseURL must use https')
  }
  const outputDir = readString(raw.outputDir, DEFAULT_OUTPUT_DIR)
  if (isAbsolute(outputDir) || outputDir.split(/[\\/]/u).includes('..')) {
    throw new Error('aliyun-image-generation: config.outputDir must be a relative path inside the session workspace')
  }
  return {
    apiKeyRef: readString(raw.apiKeyRef, DEFAULT_API_KEY_REF),
    model: readString(raw.model, DEFAULT_MODEL),
    baseURL,
    outputDir,
  }
}

function startsWithBytes(bytes, signature) {
  if (bytes.length < signature.length) return false
  for (let index = 0; index < signature.length; index += 1) {
    if (bytes[index] !== signature[index]) return false
  }
  return true
}

function mediaTypeOf(bytes) {
  if (startsWithBytes(bytes, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    return { mediaType: 'image/png', extension: 'png' }
  }
  if (startsWithBytes(bytes, [0xff, 0xd8, 0xff])) {
    return { mediaType: 'image/jpeg', extension: 'jpg' }
  }
  if (bytes.length >= 12
    && Buffer.from(bytes.subarray(0, 4)).toString('ascii') === 'RIFF'
    && Buffer.from(bytes.subarray(8, 12)).toString('ascii') === 'WEBP') {
    return { mediaType: 'image/webp', extension: 'webp' }
  }
  const head = Buffer.from(bytes.subarray(0, 6)).toString('ascii')
  if (head === 'GIF87a' || head === 'GIF89a') {
    return { mediaType: 'image/gif', extension: 'gif' }
  }
  return undefined
}

function twoDigits(value) {
  return String(value).padStart(2, '0')
}

function timestampForFile(now = new Date()) {
  return `${now.getFullYear()}${twoDigits(now.getMonth() + 1)}${twoDigits(now.getDate())}`
    + `-${twoDigits(now.getHours())}${twoDigits(now.getMinutes())}${twoDigits(now.getSeconds())}`
}

function describeTransportError(error) {
  if (error && error.name === 'TimeoutError') {
    return `timed out after ${REQUEST_TIMEOUT_MS / 1000} seconds`
  }
  return error instanceof Error ? error.message : String(error)
}

function describeApiFailure(status, payload, rawText) {
  const body = payload !== null && typeof payload === 'object' ? payload : {}
  const nested = body.error !== null && typeof body.error === 'object' ? body.error : {}
  const code = typeof body.code === 'string' ? body.code : (typeof nested.code === 'string' ? nested.code : '')
  let message = typeof body.message === 'string' ? body.message : (typeof nested.message === 'string' ? nested.message : rawText)
  message = String(message).replace(/\s+/gu, ' ').trim().slice(0, 600)
  const requestId = typeof body.request_id === 'string' ? body.request_id : ''
  let text = `Alibaba Cloud image generation failed (HTTP ${status}${code === '' ? '' : `, ${code}`})`
  if (message !== '') text += `: ${message}`
  if (status === 401 || status === 403) {
    text += ' — check that the DASHSCOPE_API_KEY credential is a valid Model Studio API key for the region of config.baseURL.'
  } else if (status === 429) {
    text += ' — rate limit or quota exceeded; wait and retry, or check the Model Studio quota.'
  }
  if (requestId !== '') text += ` (request_id: ${requestId})`
  return text
}

function normalizeParameters(args) {
  if (args === null || typeof args !== 'object' || Array.isArray(args)) {
    throw new ToolArgumentError('arguments must be an object')
  }
  const prompt = typeof args.prompt === 'string' ? args.prompt.trim() : ''
  if (prompt === '') throw new ToolArgumentError('prompt must be a non-empty string')
  const parameters = { n: args.n ?? 1, prompt_extend: true, watermark: false }
  if (!Number.isInteger(parameters.n) || parameters.n < 1 || parameters.n > MAX_IMAGES) {
    throw new ToolArgumentError(`n must be an integer from 1 to ${MAX_IMAGES}`)
  }
  if (args.size !== undefined && args.size !== null && String(args.size).trim() !== '') {
    if (typeof args.size !== 'string') throw new ToolArgumentError('size must be a string in WIDTHxHEIGHT form')
    const size = String(args.size).trim().toLowerCase().replace(/\s+/gu, '').replace(/[×*]/gu, 'x')
    const match = /^(\d+)x(\d+)$/u.exec(size)
    if (match === null) {
      throw new ToolArgumentError('size must be WIDTHxHEIGHT, for example 1024x1024')
    }
    const width = Number(match[1])
    const height = Number(match[2])
    const area = width * height
    const ratio = Math.max(width / height, height / width)
    if (!Number.isInteger(width) || !Number.isInteger(height) || area < MIN_PIXELS || area > MAX_PIXELS || ratio > 8) {
      throw new ToolArgumentError('size must have 512x512 to 2048x2048 total pixels and an aspect ratio between 1:8 and 8:1')
    }
    // The native DashScope protocol separates width and height with an asterisk.
    parameters.size = `${width}*${height}`
  }
  if (args.negative_prompt !== undefined && args.negative_prompt !== null && typeof args.negative_prompt !== 'string') {
    throw new ToolArgumentError('negative_prompt must be a string')
  }
  if (typeof args.negative_prompt === 'string' && args.negative_prompt.trim() !== '') {
    parameters.negative_prompt = args.negative_prompt.trim()
  }
  if (args.seed !== undefined && args.seed !== null) {
    if (!Number.isInteger(args.seed) || args.seed < 0 || args.seed > 2147483647) {
      throw new ToolArgumentError('seed must be an integer from 0 to 2147483647')
    }
    parameters.seed = args.seed
  }
  return { prompt, parameters }
}

async function imageBytesFromItem(item, signal) {
  if (typeof item?.b64_json === 'string' && item.b64_json.trim() !== '') {
    const encoded = item.b64_json.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/u, '')
    return Buffer.from(encoded, 'base64')
  }
  if (typeof item?.url === 'string' && item.url !== '') {
    let response
    try {
      response = await fetch(item.url, { signal })
    } catch (error) {
      if (signal.aborted) throw error
      throw new Error(`could not download the generated image: ${describeTransportError(error)}`)
    }
    if (!response.ok) throw new Error(`could not download the generated image (HTTP ${response.status})`)
    return Buffer.from(await response.arrayBuffer())
  }
  throw new Error('Alibaba Cloud image generation returned an image entry without b64_json or url')
}

export function apply(ctx, config) {
  const settings = resolveSettings(config)

  ctx.tools.register({
    name: 'generate_image',
    host: 'independent',
    description: 'Generate one or more images from a text prompt through Alibaba Cloud Model Studio (DashScope), '
      + 'save them as PNG files in the current workspace, and return the images. '
      + 'Use this tool automatically whenever the user asks you to generate, create, draw, paint, design, or illustrate an image — '
      + 'such as an illustration, poster, icon, wallpaper, photo, logo concept, or diagram artwork. '
      + 'Do not merely describe the picture or write drawing code instead of calling this tool. '
      + 'Images are generated through the configured Alibaba Cloud account and are subject to its billing and quotas.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['prompt'],
      properties: {
        prompt: {
          type: 'string',
          description: 'What to generate. Be specific and descriptive: include the subject, style, composition, lighting, colors, and any text that should appear (with its language and exact spelling).',
        },
        size: {
          type: 'string',
          description: 'Optional output size as WIDTHxHEIGHT, for example 1024x1024, 1536x1024, or 1024x1536. Total pixels must be between 512x512 and 2048x2048, and aspect ratio between 1:8 and 8:1. Omit to let the model choose the best size for the prompt.',
        },
        n: {
          type: 'integer',
          description: 'Number of images to generate, from 1 to 6. Defaults to 1. Use more than one only when the user wants several images or alternatives.',
        },
        negative_prompt: {
          type: 'string',
          description: 'Optional description of content to avoid. Supported by qwen-image-3.0 series models (the default).',
        },
        seed: {
          type: 'integer',
          description: 'Optional random seed from 0 to 2147483647 to make results reproducible.',
        },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['model', 'images'],
        properties: {
          model: { type: 'string' },
          images: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['path', 'attachmentId', 'mediaType', 'bytes', 'width', 'height'],
              properties: {
                path: { type: 'string' },
                attachmentId: { type: 'string' },
                mediaType: { type: 'string', enum: IMAGE_MEDIA_TYPES },
                bytes: { type: 'integer' },
                width: { type: 'integer' },
                height: { type: 'integer' },
              },
            },
          },
        },
      },
      render: (_args, value) => {
        const lines = [`Generated ${value.images.length} image${value.images.length === 1 ? '' : 's'} with ${value.model} (Alibaba Cloud Model Studio).`]
        for (const image of value.images) {
          lines.push(`- ${image.path} (${image.width}x${image.height})`)
        }
        lines.push('Use the saved file path(s) to reference the images in your reply.')
        return [
          { type: 'text', text: lines.join('\n') },
          ...value.images.map(image => ({
            type: 'image',
            attachment: {
              attachmentId: image.attachmentId,
              mediaType: image.mediaType,
              bytes: image.bytes,
              width: image.width,
              height: image.height,
              name: basename(image.path),
            },
          })),
        ]
      },
    },
    async execute(args, exec) {
      if (!exec.agent) throw new Error('generate_image requires an owning agent session')
      const credential = await ctx.credentials.resolve(settings.apiKeyRef)
      if (credential === undefined || credential.value.trim() === '') {
        throw new Error(`Alibaba Cloud image generation is not configured: save a Model Studio API key in the DSH credential store under the reference ${settings.apiKeyRef}.`)
      }
      const apiKey = credential.value.trim()
      const { prompt, parameters } = normalizeParameters(args)
      const body = {
        model: settings.model,
        input: { messages: [{ role: 'user', content: [{ text: prompt }] }] },
        parameters,
      }
      const cwd = ctx.workingDirectory.get(exec.agent.session)
      const outputDir = resolve(cwd, settings.outputDir)
      const signal = AbortSignal.any([exec.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)])

      let response
      try {
        response = await fetch(`${settings.baseURL}${GENERATION_PATH}`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${apiKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(body),
          signal,
        })
      } catch (error) {
        if (exec.signal.aborted) throw error
        throw new Error(`Alibaba Cloud image generation request failed: ${describeTransportError(error)}`)
      }

      let rawText = ''
      try {
        rawText = await response.text()
      } catch (error) {
        if (exec.signal.aborted) throw error
        throw new Error(`Could not read the Alibaba Cloud image generation response: ${describeTransportError(error)}`)
      }
      let payload
      try {
        payload = JSON.parse(rawText)
      } catch {
        payload = undefined
      }
      if (!response.ok) throw new Error(describeApiFailure(response.status, payload, rawText))

      const choices = Array.isArray(payload?.output?.choices) ? payload.output.choices : []
      const items = []
      for (const choice of choices) {
        const content = choice?.message?.content
        if (!Array.isArray(content)) continue
        for (const part of content) {
          if (part !== null && typeof part === 'object' && typeof part.image === 'string' && part.image.trim() !== '') {
            items.push({ url: part.image })
          }
        }
      }
      if (items.length === 0) {
        const detail = describeApiFailure(response.status, payload, rawText)
        throw new Error(`${detail}; the response contained no images`)
      }

      const ready = []
      for (const item of items) {
        let bytes
        try {
          bytes = await imageBytesFromItem(item, signal)
        } catch (error) {
          if (exec.signal.aborted) throw error
          throw error instanceof Error ? error : new Error(String(error))
        }
        if (bytes.length === 0) throw new Error('Alibaba Cloud image generation returned an empty image.')
        const type = mediaTypeOf(bytes)
        if (type === undefined) throw new Error('Alibaba Cloud image generation returned data that is not a supported PNG, JPEG, WebP, or GIF image.')
        ready.push({ bytes, type })
      }

      await mkdir(outputDir, { recursive: true })
      const stamp = timestampForFile()
      const suffix = randomBytes(4).toString('hex')
      const images = []
      for (const [index, entry] of ready.entries()) {
        const fileName = `image-${stamp}-${suffix}${ready.length > 1 ? `-${index + 1}` : ''}.${entry.type.extension}`
        const filePath = join(outputDir, fileName)
        const ref = await ctx.attachments.saveImage({
          data: new Uint8Array(entry.bytes),
          mediaType: entry.type.mediaType,
          name: fileName,
        })
        await writeFile(filePath, entry.bytes, { flag: 'wx' })
        images.push({
          path: filePath,
          attachmentId: ref.attachmentId,
          mediaType: ref.mediaType,
          bytes: ref.bytes,
          width: ref.width,
          height: ref.height,
        })
      }
      return { model: settings.model, images }
    },
  })
}
