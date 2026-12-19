import * as tf from '@tensorflow/tfjs';
import type { Compiled } from '../core/graph';
import type { Graph, Shape } from '../core/types';

/**
 * The trainable network plus a map from graph node to the TensorFlow.js layer that
 * holds its weights, which is what export and import walk.
 */
export interface BuiltModel {
  model: tf.LayersModel;
  paramLayers: Record<string, tf.layers.Layer>;
}

/**
 * Shapes in the editor are PyTorch-style (C,H,W). TensorFlow.js convolutions want
 * channels last, so images are stored as (H,W,C) inside the engine.
 */
export function toEngineShape(shape: Shape): number[] {
  return shape.length === 3 ? [shape[1], shape[2], shape[0]] : [...shape];
}

/** PyTorch's default init for Linear and Conv: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias. */
function torchInit(fanIn: number, seed: number) {
  const bound = 1 / Math.sqrt(Math.max(1, fanIn));
  return {
    kernelInitializer: tf.initializers.varianceScaling({ scale: 1 / 3, mode: 'fanIn', distribution: 'uniform', seed }),
    biasInitializer: tf.initializers.randomUniform({ minval: -bound, maxval: bound, seed: seed + 1 }),
  };
}

export function buildModel(graph: Graph, c: Compiled, seed = 0): BuiltModel {
  if (!c.valid || !c.inputId || !c.outputId) throw new Error('The graph has problems that need fixing first.');
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const tensors: Record<string, tf.SymbolicTensor> = {};
  const paramLayers: Record<string, tf.layers.Layer> = {};
  const apply = (layer: tf.layers.Layer, x: tf.SymbolicTensor | tf.SymbolicTensor[]) => layer.apply(x) as tf.SymbolicTensor;

  let input: tf.SymbolicTensor | undefined;
  let output: tf.SymbolicTensor | undefined;

  c.order.forEach((id, index) => {
    const node = byId.get(id)!;
    const p = node.params;
    const ins = c.inputs[id].map((s) => tensors[s]);
    const x = ins[0];
    const inShape = c.inShapes[id]?.[0];
    const layerSeed = seed * 1000 + index * 2 + 1;

    switch (node.kind) {
      case 'input': {
        input = tf.input({ shape: toEngineShape(c.shapes[id]) });
        tensors[id] = input;
        break;
      }
      case 'linear': {
        const layer = tf.layers.dense({
          units: Number(p.out_features),
          useBias: Boolean(p.bias),
          ...torchInit(inShape[0], layerSeed),
        });
        tensors[id] = apply(layer, x);
        paramLayers[id] = layer;
        break;
      }
      case 'conv2d': {
        const k = Number(p.kernel_size);
        const pad = Number(p.padding);
        const padded = pad > 0 ? apply(tf.layers.zeroPadding2d({ padding: pad }), x) : x;
        const layer = tf.layers.conv2d({
          filters: Number(p.out_channels),
          kernelSize: k,
          strides: Number(p.stride),
          padding: 'valid',
          useBias: Boolean(p.bias),
          ...torchInit(inShape[0] * k * k, layerSeed),
        });
        tensors[id] = apply(layer, padded);
        paramLayers[id] = layer;
        break;
      }
      case 'maxpool2d':
        tensors[id] = apply(
          tf.layers.maxPooling2d({ poolSize: Number(p.kernel_size), strides: Number(p.stride), padding: 'valid' }),
          x,
        );
        break;
      case 'avgpool2d':
        tensors[id] = apply(
          tf.layers.averagePooling2d({ poolSize: Number(p.kernel_size), strides: Number(p.stride), padding: 'valid' }),
          x,
        );
        break;
      case 'globalavgpool':
        tensors[id] = apply(tf.layers.globalAveragePooling2d({}), x);
        break;
      case 'flatten': {
        // Reorder to (C,H,W) before unrolling so the vector matches torch's nn.Flatten element for element.
        const ordered = inShape.length === 3 ? apply(tf.layers.permute({ dims: [3, 1, 2] }), x) : x;
        tensors[id] = inShape.length === 1 ? x : apply(tf.layers.flatten(), ordered);
        break;
      }
      case 'dropout':
        tensors[id] = apply(tf.layers.dropout({ rate: Number(p.p) }), x);
        break;
      case 'batchnorm': {
        // torch momentum is the weight of the new batch; Keras-style momentum is the weight of the old average.
        const layer = tf.layers.batchNormalization({
          axis: -1,
          momentum: 1 - Number(p.momentum),
          epsilon: Number(p.eps),
        });
        tensors[id] = apply(layer, x);
        paramLayers[id] = layer;
        break;
      }
      case 'layernorm': {
        const layer = tf.layers.layerNormalization({ axis: -1, epsilon: Number(p.eps) });
        tensors[id] = apply(layer, x);
        paramLayers[id] = layer;
        break;
      }
      case 'relu':
        tensors[id] = apply(tf.layers.reLU(), x);
        break;
      case 'leakyrelu':
        tensors[id] = apply(tf.layers.leakyReLU({ alpha: Number(p.negative_slope) }), x);
        break;
      case 'gelu':
        tensors[id] = apply(tf.layers.activation({ activation: 'gelu' }), x);
        break;
      case 'silu':
        tensors[id] = apply(tf.layers.activation({ activation: 'swish' }), x);
        break;
      case 'sigmoid':
        tensors[id] = apply(tf.layers.activation({ activation: 'sigmoid' }), x);
        break;
      case 'tanh':
        tensors[id] = apply(tf.layers.activation({ activation: 'tanh' }), x);
        break;
      case 'add':
        tensors[id] = apply(tf.layers.add(), ins);
        break;
      case 'concat':
        tensors[id] = apply(tf.layers.concatenate({ axis: -1 }), ins);
        break;
      case 'output':
        output = x;
        break;
    }
  });

  if (!input || !output) throw new Error('The graph has no path from Input to Output.');
  return { model: tf.model({ inputs: input, outputs: output }), paramLayers };
}
