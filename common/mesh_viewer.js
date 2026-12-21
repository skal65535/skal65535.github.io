import { initGPU, createGPUBuffer, createUniformBuffer, createTexture } from './webgpu.js';
import { canvasUV, onPinch } from './touch.js';
import { meshLoader } from './mesh.js';

function orbitControls(canvas, cam) {
  const pointers = new Map();
  let radius;
  const zoom = value => { cam.radius = Math.min(100, Math.max(.0001, value)); };
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, canvasUV(canvas, e));
    if (pointers.size === 2) radius = cam.radius;
  });
  canvas.addEventListener('pointermove', e => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const [x, y] = canvasUV(canvas, e);
    if (pointers.size === 1) {
      cam.theta += (prev[0] - x) * 140;
      cam.phi += (y - prev[1]) * 140;
    }
    pointers.set(e.pointerId, [x, y]);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, e => pointers.delete(e.pointerId));
  }
  onPinch(canvas, ({ scale }) => zoom(radius / scale));
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    zoom(cam.radius * (e.deltaY > 0 ? 1.05 : 1 / 1.05));
  }, { passive: false });
}

export function uploadMesh(render, { vtx, tris, colors }, boxes, pipeline) {
  const { device } = render;
  const buffers = {};
  try {
    buffers.tris = createGPUBuffer(device, tris, GPUBufferUsage.INDEX);
    buffers.vtx = createGPUBuffer(device, vtx, GPUBufferUsage.VERTEX);
    if (boxes) {
      buffers.bbox = createGPUBuffer(device, boxes(tris, vtx), GPUBufferUsage.VERTEX);
    } else {
      buffers.colors = createGPUBuffer(device, colors, GPUBufferUsage.VERTEX);
    }
    const next = {
      ...render, GPU: { ...render.GPU, ...buffers },
      nb_tris: tris.length / 3, nb_vtx: vtx.length / 3,
      txt_info2: String(tris.length / 3), txt_info3: String(vtx.length / 3),
    };
    pipeline(next);
    for (const key of Object.keys(buffers)) render.GPU[key]?.destroy();
    Object.assign(render, next);
  } catch (error) {
    for (const buffer of Object.values(buffers)) buffer.destroy();
    throw error;
  }
}

export async function meshViewer(canvas, params, meshes, pipeline, uniforms, boxes) {
  const { device, format, context } = await initGPU(canvas);
  const render = {
    device, textureFormat: format, frame: {}, txt_info2: '', txt_info3: '',
    GPU: { uniforms: createUniformBuffer(device, 68 * 4) },
  };
  const load = meshLoader();
  const status = document.createElement('div');
  status.setAttribute('role', 'status');
  canvas.before(status);
  let active, animation;

  async function select() {
    const index = params.mesh;
    status.textContent = 'Loading ' + meshes[index] + '…';
    try {
      const data = await load(meshes[index]);
      if (!data) return;
      uploadMesh(render, data, boxes, pipeline);
      active = index;
      status.textContent = '';
      if (animation == null) animation = requestAnimationFrame(frame);
    } catch (error) {
      status.textContent = 'Mesh load failed: ' + error.message;
      if (active != null) {
        params.mesh = active;
        params.gui?.updateDisplay();
      }
    }
  }

  function resize() {
    const depth = createTexture(device, canvas.width, canvas.height, 'depth24plus',
                                GPUTextureUsage.RENDER_ATTACHMENT);
    render.GPU.depth_texture?.destroy();
    render.GPU.depth_texture = depth;
  }
  resize();
  window.addEventListener('resize', () => {
    canvas.width = innerWidth * .9;
    canvas.height = innerHeight * .8;
    resize();
  });
  orbitControls(canvas, params.cam);
  const fpsLabel = document.getElementById('fps');
  let fps = 60;
  function frame(now) {
    const elapsed = now - render.time_stamp;
    if (fpsLabel && elapsed > 1) {
      fps = Math.round(fps * .8 + 200 / elapsed);
      fpsLabel.textContent = fps + ' fps';
    }
    render.time_stamp = now;
    const encoder = device.createCommandEncoder();
    uniforms(render);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: render.GPU.depth_texture.createView(),
        depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store',
      },
    });
    pass.setPipeline(render.visu_pipeline);
    pass.setBindGroup(0, render.visu_bind_group);
    pass.draw(3, params.method === 0 ? render.nb_tris : 1);
    pass.end();
    device.queue.submit([encoder.finish()]);
    if (params.cam.auto_rotate) params.cam.theta -= .07;
    animation = requestAnimationFrame(frame);
  }
  device.lost.then(info => {
    cancelAnimationFrame(animation);
    status.textContent = 'GPU device lost. Reload the page. ' + info.message;
  });
  return { render, select, rebuild() { if (active != null) pipeline(render); } };
}

// Matrix functions come from common/matrix.js on both pages.
export function updateCamera(render, canvas, cam) {
  const aspect = canvas.width / canvas.height;
  render.frame.fx = 1. / Math.tan(cam.fov * Math.PI / 360.);
  render.frame.fy = aspect * render.frame.fx;
  render.frame.proj = perspective(render.frame.fx, render.frame.fy,
                                  cam.znear, cam.zfar);
  const theta = cam.theta * Math.PI / 180.;
  const phi = cam.phi * Math.PI / 180.;
  render.frame.view = look_at(
      [ cam.radius * Math.cos(theta) * Math.cos(phi),
        cam.radius *                   Math.sin(phi),
        cam.radius * Math.sin(theta) * Math.cos(phi), ],
      [0., 0., 0.], [0., 1., 0.]);

  const ltheta = render.time_stamp * 0.0005;
  const light = normalize([Math.cos(ltheta) * .5, 1., Math.sin(ltheta) * .4]);
  const light_dir = new Float32Array(light);
  // transmit
  render.device.queue.writeBuffer(render.GPU.uniforms,  0 * 4, render.frame.view);
  render.device.queue.writeBuffer(render.GPU.uniforms, 16 * 4, inverse(render.frame.view));
  render.device.queue.writeBuffer(render.GPU.uniforms, 32 * 4, render.frame.proj);
  render.device.queue.writeBuffer(render.GPU.uniforms, 56 * 4, light_dir);
}
