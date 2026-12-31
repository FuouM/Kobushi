/**
 * neural.ts — how the neural methods run a model.
 *
 * The models of fcpe.ts, astraf0.ts, hspe.ts and the vocoders are not bundled
 * (too big, or not free to pass on) and neither is a runtime for them: the caller loads the ONNX file with the
 * runtime of their choice and hands over a `ModelRunner`. For ONNX Runtime
 * (onnxruntime-node, onnxruntime-web) `ortRunner` makes one:
 *
 *   import * as ort from 'onnxruntime-node';
 *   const session = await ort.InferenceSession.create('fcpe.onnx');
 *   const track = await fcpe(x, sampleRate, ortRunner(ort, session));
 *
 * The library computes a model's inputs and interprets its outputs; the
 * runner only maps named float32 tensors to named float32 tensors.
 */

export interface ModelTensor {
  data: Float32Array;
  dims: readonly number[];
}

/** Evaluate a model: input tensors by name → output tensors by name. */
export type ModelRunner = (inputs: Record<string, ModelTensor>) => Promise<Record<string, ModelTensor>>;

/** The part of the `onnxruntime-*` module that `ortRunner` uses. */
export interface OrtModule<T> {
  Tensor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => T;
}

/** The part of an ONNX Runtime `InferenceSession` that `ortRunner` uses. */
export interface OrtSession<T> {
  run(feeds: Record<string, T>): Promise<{ readonly [name: string]: { readonly data: unknown; readonly dims: readonly number[] } }>;
}

/** A `ModelRunner` over an ONNX Runtime session. */
export function ortRunner<T>(ort: OrtModule<T>, session: OrtSession<T>): ModelRunner {
  return async (inputs) => {
    const feeds: Record<string, T> = {};
    for (const [name, t] of Object.entries(inputs)) feeds[name] = new ort.Tensor('float32', t.data, t.dims);
    const out: Record<string, ModelTensor> = {};
    for (const [name, t] of Object.entries(await session.run(feeds))) {
      if (!(t.data instanceof Float32Array)) throw new Error(`model output ${name} is not float32`);
      out[name] = { data: t.data, dims: t.dims };
    }
    return out;
  };
}

/** The named output, checked against the dimensions it should have (−1 = any). */
export function modelOutput(outputs: Record<string, ModelTensor>, name: string, dims: readonly number[]): ModelTensor {
  const t = outputs[name];
  if (!t) throw new Error(`the model has no output "${name}" (it has ${Object.keys(outputs).join(', ') || 'none'})`);
  if (t.dims.length !== dims.length || dims.some((d, i) => d !== -1 && d !== t.dims[i])) {
    throw new Error(`model output "${name}" is [${t.dims.join(', ')}], expected [${dims.map((d) => (d === -1 ? '*' : d)).join(', ')}]`);
  }
  return t;
}
