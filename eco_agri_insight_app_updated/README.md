# EcoAgri Insight

跨境生态农业产品多语言评论文本分析、预处理分析与消费洞察 Streamlit App。

## 页面流程

文字输入或上传 Excel/CSV  
→ 文本分析  
→ 预处理分析  
→ 评论级证据分流  
→ 双路径仲裁  
→ 跨市场聚合  
→ 反证确认  
→ 市场可信度判定  
→ 洞察验证  
→ 下载报告

## 运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

输入文件至少包含 `review` 列，建议包含：

- `market`
- `language`
- `stars`
- `eco_tag`

也兼容常见中文列名，例如“评论内容”“市场”“语言”“星级”“生态农业标签”。
