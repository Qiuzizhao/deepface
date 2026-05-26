# 模型文件说明

由于模型文件较大（约 150MB+），本演示代码未包含实际的 .onnx 文件。为了使应用正常运行，请按照以下步骤操作：

1. **下载模型**:
   - `inswapper_128_uint8.onnx`: 建议下载量化版本（uint8），体积更小，CPU 运行更快。
   - `mobilefacenet_uint8.onnx`: 用于提取人脸特征的轻量级模型。

2. **放置文件**:
   将下载好的文件重命名并放置在此目录下：
   - `models/inswapper_128_uint8.onnx`
   - `models/mobilefacenet_uint8.onnx`

3. **模型来源建议**:
   - 可以从 Hugging Face (如 `deepinsight/inswapper`) 或 GitHub 的相关开源项目（如 `facefusion`, `roop`）中获取模型。
   - 搜索 "inswapper_128 onnx" 或 "mobilefacenet onnx" 即可找到下载链接。

4. **跨域提示**:
   在本地直接打开 `index.html` 可能无法加载模型（CORS 限制）。建议使用 VS Code 的 `Live Server` 插件或简单的 Python 服务器运行：
   ```bash
   python -m http.server 8000
   ```
   然后在浏览器访问 `http://localhost:8000`。
