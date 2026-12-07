{
  inputs = {
    kernel-builder.url = "github:huggingface/kernels/v0.19.1";
  };
  outputs =
    { self, kernel-builder, ... }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
