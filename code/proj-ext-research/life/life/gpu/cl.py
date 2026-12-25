"""最小 OpenCL 运行时（只用 ctypes，不装任何东西；驱动自带 OpenCL）。
签名逐条对齐 Khronos 官方文档与 OpenCL-Headers/CL/cl.h。句柄一律存 int，只在传给 API 时包 c_void_p。
CPU 是参考实现，这里只是调度换挡（结果与调度分离）。"""
import ctypes as c

_cl = c.CDLL(r"C:\Windows\System32\OpenCL.dll")
P, U32, U64, I32, SZ = c.c_void_p, c.c_uint32, c.c_uint64, c.c_int32, c.c_size_t
_cl.clGetPlatformIDs.argtypes = [U32, c.POINTER(P), c.POINTER(U32)]
_cl.clGetDeviceIDs.argtypes = [P, U64, U32, c.POINTER(P), c.POINTER(U32)]
_cl.clCreateContext.restype = P; _cl.clCreateContext.argtypes = [P, U32, c.POINTER(P), P, P, c.POINTER(I32)]
_cl.clCreateCommandQueue.restype = P; _cl.clCreateCommandQueue.argtypes = [P, P, U64, c.POINTER(I32)]
_cl.clCreateProgramWithSource.restype = P; _cl.clCreateProgramWithSource.argtypes = [P, U32, c.POINTER(c.c_char_p), c.POINTER(SZ), c.POINTER(I32)]
_cl.clBuildProgram.argtypes = [P, U32, c.POINTER(P), c.c_char_p, P, P]
_cl.clCreateKernel.restype = P; _cl.clCreateKernel.argtypes = [P, c.c_char_p, c.POINTER(I32)]
_cl.clCreateBuffer.restype = P; _cl.clCreateBuffer.argtypes = [P, U64, SZ, P, c.POINTER(I32)]
_cl.clSetKernelArg.restype = I32; _cl.clSetKernelArg.argtypes = [P, U32, SZ, P]
_cl.clEnqueueWriteBuffer.restype = I32; _cl.clEnqueueWriteBuffer.argtypes = [P, P, U32, SZ, SZ, P, U32, P, P]
_cl.clEnqueueReadBuffer.restype = I32; _cl.clEnqueueReadBuffer.argtypes = [P, P, U32, SZ, SZ, P, U32, P, P]
_cl.clEnqueueNDRangeKernel.restype = I32; _cl.clEnqueueNDRangeKernel.argtypes = [P, P, U32, P, P, P, U32, P, P]
_cl.clFinish.restype = I32; _cl.clFinish.argtypes = [P]
_cl.clReleaseMemObject.argtypes = [P]
# 事件 API（60号根修：非阻塞上传的 staging 槽复用前须等 DMA 真完成）
_cl.clWaitForEvents.restype = I32; _cl.clWaitForEvents.argtypes = [U32, c.POINTER(P)]
_cl.clReleaseEvent.restype = I32; _cl.clReleaseEvent.argtypes = [P]


def _ck(r, what):
    if r != 0:
        raise RuntimeError(f"{what} err={r}")


class Device:
    def __init__(self):
        n = U32(); _cl.clGetPlatformIDs(0, None, c.byref(n)); plats = (P * n.value)(); _cl.clGetPlatformIDs(n.value, plats, None)
        self.dev = P(); nd = U32(); _ck(_cl.clGetDeviceIDs(plats[0], 0xFFFFFFFF, 1, c.byref(self.dev), c.byref(nd)), "GetDeviceIDs")
        e = I32()
        self.ctx = _cl.clCreateContext(None, 1, c.byref(self.dev), None, None, c.byref(e)); _ck(e.value, "CreateContext")
        self.q = _cl.clCreateCommandQueue(self.ctx, self.dev, 0, c.byref(e)); _ck(e.value, "CreateQueue")
        self._kernels = {}

    def program(self, src: bytes):
        e = I32()
        prog = _cl.clCreateProgramWithSource(self.ctx, 1, c.byref(c.c_char_p(src)), None, c.byref(e))
        _ck(_cl.clBuildProgram(prog, 1, c.byref(self.dev), None, None, None), "BuildProgram")
        return prog

    def kernel(self, prog, name):
        key = (int(prog) if isinstance(prog, int) else prog.value, name)
        if key not in self._kernels:
            e = I32(); self._kernels[key] = _cl.clCreateKernel(prog, name.encode(), c.byref(e)); _ck(e.value, "CreateKernel")
        return self._kernels[key]

    def upload(self, np_arr):
        e = I32(); b = _cl.clCreateBuffer(self.ctx, 0x04, np_arr.nbytes, None, c.byref(e)); _ck(e.value, "CreateBuffer")
        _ck(_cl.clEnqueueWriteBuffer(self.q, P(b), 1, 0, np_arr.nbytes, c.cast(np_arr.ctypes.data, P), 0, None, None), "Write")
        return b

    def empty(self, nbytes):
        e = I32(); b = _cl.clCreateBuffer(self.ctx, 0x04, nbytes, None, c.byref(e)); _ck(e.value, "CreateBuffer")
        return b

    def download(self, b, np_arr):
        _ck(_cl.clEnqueueReadBuffer(self.q, P(b), 1, 0, np_arr.nbytes, c.cast(np_arr.ctypes.data, P), 0, None, None), "Read")

    def run(self, k, mems, ints, g, local=None, floats=()):
        """floats：浮点标量参数，接在 ints 之后（顺序与内核签名一致）。"""
        for i, m in enumerate(mems):
            slot = P(m); _ck(_cl.clSetKernelArg(P(k), i, c.sizeof(P), c.byref(slot)), f"arg{i}")
        for j, v in enumerate(ints, len(mems)):
            x = I32(v); _ck(_cl.clSetKernelArg(P(k), j, c.sizeof(I32), c.byref(x)), f"arg{j}")
        for j, v in enumerate(floats, len(mems) + len(ints)):
            x = c.c_float(v); _ck(_cl.clSetKernelArg(P(k), j, c.sizeof(c.c_float), c.byref(x)), f"argf{j}")
        gs = (SZ * len(g))(*g); ls = (SZ * len(local))(*local) if local else None
        _ck(_cl.clEnqueueNDRangeKernel(self.q, P(k), len(g), None, gs, ls, 0, None, None), "NDRange")

    def finish(self):
        _cl.clFinish(self.q)

    def free(self, b):
        _cl.clReleaseMemObject(P(b))
