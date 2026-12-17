# 阿里云图片生成插件 · dsh-aliyun-image

> 为 DeepSeek Harness 注册 generate_image 工具的本地插件

## 简介
为 DeepSeek Harness 注册 generate_image 工具的本地插件：调用阿里云百炼 DashScope 的 Qwen-Image 模型完成文生图，并把图片保存到当前会话工作区的 generated_images/ 目录。

## 功能与内容
- 注册 generate_image 工具，默认模型 qwen-image-3.0-pro
- 通过 DSH 凭据服务读取 DASHSCOPE_API_KEY
- 自动下载并保存生成的图片
- 仅支持文生图

## 技术栈
Node.js（DSH 本地插件）、阿里云百炼 DashScope API

## 目录结构
```text
dsh-aliyun-image/
├── locale/
├── .gitignore
├── cordis.patch.yml
├── icon.svg
├── index.js
├── package.json
├── README.md
```

## 运行说明
按 README 安装到 DSH 插件目录并配置 DASHSCOPE_API_KEY

## 备注
不含任何 API Key。
本仓库由本地项目整理后上传：已剔除 node_modules、虚拟环境、构建产物、模型权重、数据库等大文件，敏感配置（.env、API Key、口令）已移除或脱敏。
