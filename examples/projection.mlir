module {
  func.func @projection(%x: tensor<128x768xf32>, %weight: tensor<768x3072xf32>, %bias: tensor<3072xf32>) -> tensor<128x3072xf32> {
    %mm = "forge.matmul"(%x, %weight) : (tensor<128x768xf32>, tensor<768x3072xf32>) -> tensor<128x3072xf32>
    %sum = "forge.bias_add"(%mm, %bias) : (tensor<128x3072xf32>, tensor<3072xf32>) -> tensor<128x3072xf32>
    %y = "forge.gelu"(%sum) : (tensor<128x3072xf32>) -> tensor<128x3072xf32>
    return %y : tensor<128x3072xf32>
  }
}
