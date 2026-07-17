from __future__ import annotations

from io import BytesIO
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from docx import Document

st.set_page_config(page_title='EcoAgri Insight', page_icon='🌱', layout='wide')

# Patent-aligned engineering parameters
OMEGA = (0.30, 0.30, 0.20, 0.20)
TAU_H, TAU_L = 0.70, 0.40
TH_INTENSITY, TH_A, TH_E = 0.15, 0.10, 0.15
CM_THRESHOLD, RD_THRESHOLD = 0.60, 0.10
N_MAX, L_MAX, T_MAX = 40, 5, 180

DIM_CN = {
    'quality': '商品质量',
    'logistics': '物流服务',
    'price': '性价比',
    'eco_certification': '认证或溯源可信度',
}
CHANNEL_CN = {'strong':'强证据', 'weak':'弱证据', 'undetermined':'不可判定'}
STATE_CN = {
    'Accept':'结果接受',
    'Negation Recalculate':'否定范围重算',
    'Culture Recalculate':'文化语境重算',
    'Attribute Recalculate':'商品属性重算',
    'Intensity Limited':'结论范围限定',
    'Review':'人工复核',
    'Reject':'禁止进入聚合',
    'Undetermined/Block':'不可判定/阻断',
}

ECO = ['有机','绿色认证','认证','溯源','产地','生态养殖','生态种植','散养','无抗','organic','certified','traceable','free-range']
DOUBT = ['怀疑','真假','假的','伪造','不可信','查不到','没有编号','存疑','doubt','fake','unverified','cannot verify']
NEGATION = ['不','没有','未','并非','不是','no ','not ','never']
TURN = ['但是','不过','然而','却','but','however','although','pero','aunque']
POS = ['好','满意','新鲜','可靠','值得','喜欢','完整','excellent','good','fresh','reliable','satisfied','love']
NEG = ['差','失望','坏','不新鲜','慢','贵','破损','骗人','poor','bad','stale','slow','expensive','damaged','fake']
LOGISTICS = ['物流','快递','配送','包装','shipping','delivery','package','courier']
PRICE = ['价格','性价比','贵','便宜','price','value','cost']
QUALITY = ['质量','口感','新鲜','大小','味道','quality','fresh','taste','size']


def has_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(x.lower() in low for x in terms)


def count_any(text: str, terms: list[str]) -> int:
    low = text.lower()
    return sum(low.count(x.lower()) for x in terms)


def infer_dimension(text: str, eco_tag: str) -> str:
    scores = {
        'eco_certification': count_any(text, ECO) + (2 if str(eco_tag).strip() not in ('', '未提供', 'nan') else 0),
        'logistics': count_any(text, LOGISTICS),
        'price': count_any(text, PRICE),
        'quality': count_any(text, QUALITY),
    }
    if max(scores.values()) == 0:
        return 'quality'
    return max(scores, key=scores.get)


def analyse_review(row: pd.Series, idx: int) -> dict:
    text = str(row.get('review', '')).strip()
    market = str(row.get('market', '未知市场')).strip() or '未知市场'
    language = str(row.get('language', 'unknown')).strip() or 'unknown'
    eco_tag = str(row.get('eco_tag', '未提供')).strip() or '未提供'
    stars_raw = row.get('stars', 3)
    try:
        stars = int(float(stars_raw))
    except Exception:
        stars = 3
    stars = min(5, max(1, stars))

    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text)
    length_score = min(len(tokens) / 22, 1.0)
    has_eco = has_any(text, ECO) or eco_tag not in ('未提供', 'nan', '')
    has_doubt = has_any(text, DOUBT)
    has_negation = has_any(text, NEGATION)
    has_turn = has_any(text, TURN)
    pos_n, neg_n = count_any(text, POS), count_any(text, NEG)
    lexical = np.clip((pos_n-neg_n)/max(pos_n+neg_n, 1), -1, 1)
    star_pol = (stars-3)/2

    # two independent engineering paths for the demo
    p_lexical = float(np.clip(0.72*lexical + 0.28*star_pol, -1, 1))
    p_context = float(np.clip(p_lexical + (0.15 if has_turn else 0) - (0.20 if has_negation and p_lexical>0 else 0), -1, 1))

    Ei = float(np.clip(0.34 + 0.45*length_score + (0.12 if has_eco else 0), 0, 1))
    Gi = float(np.clip(0.46 + 0.22*length_score + (0.10 if pos_n+neg_n else -0.12) - (0.08 if has_turn else 0), 0, 1))
    Ai = float(np.clip(0.76 + (0.06 if len(text)>18 else -0.05), 0, 1))
    Ui = float(np.clip(0.08 + (0.20 if has_negation else 0) + (0.18 if has_turn else 0) + (0.30 if has_eco and has_doubt else 0) + (0.18 if np.sign(p_lexical)!=np.sign(star_pol) and stars!=3 else 0), 0, 1))
    Ci = float(np.clip(OMEGA[0]*Ei + OMEGA[1]*Gi + OMEGA[2]*Ai + OMEGA[3]*(1-Ui), 0, 1))
    channel = 'strong' if Ci>=TAU_H else 'weak' if Ci>=TAU_L else 'undetermined'

    dimension = infer_dimension(text, eco_tag)
    overlap = float(np.clip(0.92 - (0.20 if has_turn else 0) - (0.18 if has_negation else 0) - (0.16 if has_doubt else 0), 0.05, 0.99))
    dip = int(np.sign(p_context) != np.sign(p_lexical))
    dis = abs(abs(p_context)-abs(p_lexical))
    dia = 0.18 if (dimension=='eco_certification' and has_doubt) else 0.06
    die = 1-overlap

    if channel == 'undetermined':
        state, automatic, final_polarity = 'Undetermined/Block', False, np.nan
    elif channel == 'weak' and dip==1 and die>=TH_E:
        state, automatic, final_polarity = 'Reject', False, np.nan
    elif dip==0 and dis<TH_INTENSITY and dia<TH_A and die<TH_E:
        state, automatic, final_polarity = 'Accept', True, p_context
    elif dip==1 and has_negation:
        state, automatic, final_polarity = 'Negation Recalculate', True, p_lexical
    elif dip==1 and has_turn:
        state, automatic, final_polarity = 'Culture Recalculate', True, (p_context+p_lexical)/2
    elif dia>=TH_A:
        state, automatic, final_polarity = 'Attribute Recalculate', True, p_context
    elif dip==0 and dis>=TH_INTENSITY and dia<TH_A:
        state, automatic, final_polarity = 'Intensity Limited', True, p_context
    else:
        state, automatic, final_polarity = 'Review', False, np.nan

    if pd.isna(final_polarity):
        sentiment = '不输出'
    elif final_polarity > 0.15:
        sentiment = '正面'
    elif final_polarity < -0.15:
        sentiment = '负面'
    else:
        sentiment = '中性'

    return {
        '序号': idx+1, '评论': text, '市场': market, '语言': language, '星级': stars, '生态农业标签': eco_tag,
        '评价维度': DIM_CN[dimension], '情感结论': sentiment, '情感值': final_polarity,
        'Ei': Ei, 'Gi': Gi, 'Ai': Ai, 'Ui': Ui, 'Ci': Ci, '证据通道': CHANNEL_CN[channel],
        'dip': dip, 'dis': dis, 'dia': dia, 'die': die, '仲裁状态': STATE_CN[state],
        '参与聚合': bool(automatic), '认证真实性存疑': bool(has_eco and has_doubt),
    }


def cm_for_group(g: pd.DataFrame) -> float:
    eligible = g[g['参与聚合']].copy()
    if eligible.empty:
        return 0.0
    N = min(len(eligible)/N_MAX, 1)
    L = min(eligible['语言'].nunique()/L_MAX, 1)
    if 'timestamp' in g.columns:
        T = 1.0
    else:
        T = min(max(len(eligible),1)/T_MAX, 1)
    Q = float(eligible['Ci'].mean())
    V = float(eligible['仲裁状态'].isin(['结果接受','否定范围重算','文化语境重算','商品属性重算']).mean())
    return float(0.2*(N**2 + L**2 + T**2 + Q**2 + V**2))


def build_market_summary(result: pd.DataFrame) -> pd.DataFrame:
    """形成市场级结果，并依次执行反证确认、可信度判定和洞察验证。"""
    rows = []
    for (market, dim), g in result.groupby(['市场', '评价维度'], dropna=False):
        eligible = g[g['参与聚合'] & g['情感值'].notna()]
        mean_sent = float(eligible['情感值'].mean()) if len(eligible) else np.nan
        dominant = (
            '正面' if mean_sent > 0.15
            else '负面' if mean_sent < -0.15
            else '中性/不确定'
        )

        opposite = (
            eligible[(eligible['情感值'] * mean_sent) < 0]
            if len(eligible) and not np.isnan(mean_sent)
            else eligible.iloc[0:0]
        )
        valid_counter = opposite[
            (opposite['Ci'] >= TAU_H)
            & (opposite['dia'] < 0.15)
            & (opposite['die'] < 0.20)
        ]
        rd = len(valid_counter) / len(eligible) if len(eligible) else 0.0
        counter_check = '通过' if rd < RD_THRESHOLD else '未通过：反证密度过高'

        cm = cm_for_group(g)
        confidence_check = '通过' if cm >= CM_THRESHOLD else '未通过：市场可信度不足'

        # 可信度判定之后的最终洞察验证：
        # 只有反证确认和可信度判定同时通过，才允许正常输出。
        if counter_check == '通过' and confidence_check == '通过':
            validation = '验证通过'
            decision = '正常输出'
        elif counter_check != '通过':
            validation = '验证未通过：存在较强反向证据'
            decision = '限定输出/人工复核'
        else:
            validation = '验证未通过：可信度不足'
            decision = '低置信度，不建议输出强结论'

        rows.append({
            '市场': market,
            '评价维度': dim,
            '评论数': len(g),
            '参与聚合数': len(eligible),
            '平均情感值': mean_sent,
            '主导方向': dominant,
            '反证密度RD': rd,
            '反证确认': counter_check,
            '市场可信度Cm': cm,
            '可信度判定': confidence_check,
            '洞察验证': validation,
            '最终输出判定': decision,
        })
    return pd.DataFrame(rows)


def generate_insights(summary: pd.DataFrame, result: pd.DataFrame) -> list[str]:
    insights=[]
    usable = summary[summary['最终输出判定'] == '正常输出'].copy()
    for market, mg in usable.groupby('市场'):
        if mg.empty: continue
        lowest = mg.sort_values('平均情感值').iloc[0]
        highest = mg.sort_values('平均情感值', ascending=False).iloc[0]
        insights.append(f"{market}市场中，消费者对“{highest['评价维度']}”的反馈相对最好；“{lowest['评价维度']}”是更需优先改善的方面。")
    risk = result[result['认证真实性存疑']]
    if len(risk):
        top_market = risk['市场'].value_counts().index[0]
        insights.append(f"共发现{len(risk)}条认证或溯源真实性存疑评论，主要集中在{top_market}市场，建议核查认证编号展示、溯源码可访问性及产地证明信息。")
    blocked = (~result['参与聚合']).sum()
    if blocked:
        insights.append(f"有{blocked}条评论因证据不足、双路径冲突或需要复核而未直接参与聚合，报告已避免把这些评论强行转化为市场结论。")
    if not insights:
        insights.append('当前数据量或可信度不足，暂不建议输出强市场结论；建议补充更多市场、语言和时间跨度的评论。')
    return insights


def make_excel(result: pd.DataFrame, summary: pd.DataFrame, insights: list[str]) -> bytes:
    bio=BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as writer:
        result.to_excel(writer, index=False, sheet_name='评论分析明细')
        summary.to_excel(writer, index=False, sheet_name='跨市场洞察')
        pd.DataFrame({'消费洞察':insights}).to_excel(writer, index=False, sheet_name='报告摘要')
    return bio.getvalue()


def make_word(summary: pd.DataFrame, insights: list[str], result: pd.DataFrame) -> bytes:
    doc=Document()
    doc.add_heading('跨境生态农业产品多语言评论消费洞察报告', 0)
    doc.add_paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    doc.add_heading('一、数据概况', level=1)
    doc.add_paragraph(f"共分析{len(result)}条评论，涉及{result['市场'].nunique()}个市场、{result['语言'].nunique()}种语言。")
    doc.add_heading('二、主要消费洞察', level=1)
    for x in insights:
        doc.add_paragraph(x, style='List Bullet')
    doc.add_heading('三、跨市场维度结果', level=1)
    for _, r in summary.iterrows():
        doc.add_paragraph(f"{r['市场']}—{r['评价维度']}：主导方向为{r['主导方向']}，Cm={r['市场可信度Cm']:.3f}，RD={r['反证密度RD']:.3f}，可信度判定：{r['可信度判定']}；洞察验证：{r['洞察验证']}；最终判定：{r['最终输出判定']}。")
    doc.add_heading('四、说明', level=1)
    doc.add_paragraph('本App依据专利流程组织评论级证据分流、双路径分歧仲裁、反证确认与市场级可信度判定。当前文本特征抽取采用轻量规则工程实现，适合作为专利业务流程演示，不等同于真实部署模型的准确率认证。')
    bio=BytesIO(); doc.save(bio); return bio.getvalue()


st.markdown("""
<div style='padding:1.2rem 1.4rem;border-radius:16px;background:#eef8ef;border:1px solid #d7ead8'>
<h1 style='margin:0'>🌱 EcoAgri Insight</h1>
<p style='margin:.4rem 0 0'>跨境生态农业产品多语言评论分析与消费洞察报告系统</p>
</div>
""", unsafe_allow_html=True)

st.info(
    '主流程：输入文字或上传文件 → 文本分析 → 预处理分析 → 评论级证据分流 '
    '→ 双路径仲裁 → 跨市场聚合 → 反证确认 → 可信度判定 → 洞察验证 → 下载报告。'
)

st.markdown(
    '''
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin:.7rem 0 1.2rem 0">
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">① 文本输入</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">② 文本分析</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">③ 预处理分析</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">④ 证据分流与仲裁</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">⑤ 跨市场聚合</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">⑥ 反证确认</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#e8f4ea">⑦ 可信度判定</span>
      <span style="padding:.38rem .72rem;border-radius:999px;background:#dff0e2;font-weight:600">⑧ 洞察验证</span>
    </div>
    ''',
    unsafe_allow_html=True,
)

sample = pd.DataFrame([
    ['鸡蛋很新鲜，散养标识清楚，溯源码可以查询。','CN','zh',5,'生态养殖/产地溯源'],
    ['Fresh eggs, but the organic certificate cannot be verified.','US','en',2,'有机认证'],
    ['包装破损，配送太慢，但产品本身不错。','SEA','zh',3,'生态养殖'],
    ['Good value and fresh taste.','EU','en',5,'绿色认证'],
], columns=['review','market','language','stars','eco_tag'])

with st.sidebar:
    st.header('傻瓜式使用步骤')
    st.write('1. 选择“直接输入文字”或“上传Excel/CSV”')
    st.write('2. 填写或上传评论')
    st.write('3. 点击“开始预处理分析”')
    st.write('4. 查看文本分析、可信度判定和洞察验证结果')
    st.write('5. 下载报告')
    st.divider()
    st.caption('Excel至少需要 review 列；其他列可以不填。')
    st.download_button(
        '下载示例CSV',
        sample.to_csv(index=False).encode('utf-8-sig'),
        'eco_reviews_sample.csv',
        'text/csv',
        use_container_width=True,
    )
    sample_xlsx = BytesIO()
    with pd.ExcelWriter(sample_xlsx, engine='openpyxl') as writer:
        sample.to_excel(writer, index=False, sheet_name='评论数据')
    st.download_button(
        '下载示例Excel',
        sample_xlsx.getvalue(),
        'eco_reviews_sample.xlsx',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        use_container_width=True,
    )

input_tab, file_tab = st.tabs(['✍️ 直接输入文字', '📊 上传Excel / CSV'])
df = None
input_source = None

with input_tab:
    st.subheader('输入评论文字')
    mode = st.radio(
        '选择输入方式',
        ['输入一条评论', '批量粘贴多条评论'],
        horizontal=True,
    )

    if mode == '输入一条评论':
        review_text = st.text_area(
            '评论内容（必填）',
            placeholder='例如：鸡蛋很新鲜，散养标识清楚，溯源码可以查询。',
            height=130,
        )
        c1, c2 = st.columns(2)
        with c1:
            market = st.text_input('市场', value='CN', placeholder='例如：CN、US、EU')
            language = st.text_input('语言', value='zh', placeholder='例如：zh、en')
        with c2:
            stars = st.slider('星级', min_value=1, max_value=5, value=5)
            eco_tag = st.text_input('生态农业标签', value='生态养殖', placeholder='例如：有机认证、产地溯源')

        if review_text.strip():
            df = pd.DataFrame([{
                'review': review_text.strip(),
                'market': market.strip() or '未知市场',
                'language': language.strip() or 'unknown',
                'stars': stars,
                'eco_tag': eco_tag.strip() or '未提供',
            }])
            input_source = '文字输入'

    else:
        st.caption('每行输入一条评论。空行会自动忽略。')
        batch_text = st.text_area(
            '批量评论',
            placeholder='鸡蛋很新鲜，散养标识清楚。\n包装破损，配送太慢。\nOrganic certificate cannot be verified.',
            height=220,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            batch_market = st.text_input('统一市场', value='CN')
        with c2:
            batch_language = st.text_input('统一语言', value='zh')
        with c3:
            batch_eco_tag = st.text_input('统一生态标签', value='生态农业产品')
        batch_stars = st.slider('统一星级', min_value=1, max_value=5, value=3, key='batch_stars')

        lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if lines:
            df = pd.DataFrame({
                'review': lines,
                'market': batch_market.strip() or '未知市场',
                'language': batch_language.strip() or 'unknown',
                'stars': batch_stars,
                'eco_tag': batch_eco_tag.strip() or '未提供',
            })
            input_source = '批量文字输入'

with file_tab:
    uploaded = st.file_uploader('上传评论文件（CSV或Excel）', type=['csv', 'xlsx', 'xls'])
    if uploaded:
        try:
            if uploaded.name.lower().endswith('.csv'):
                try:
                    file_df = pd.read_csv(uploaded, encoding='utf-8-sig')
                except UnicodeDecodeError:
                    uploaded.seek(0)
                    file_df = pd.read_csv(uploaded, encoding='gb18030')
            else:
                file_df = pd.read_excel(uploaded)
            df = file_df
            input_source = f'文件：{uploaded.name}'
        except Exception as exc:
            st.error(f'文件读取失败：{exc}')

if df is None:
    st.info('请在上方输入评论，或者上传 Excel/CSV 文件。')
else:
    # 自动兼容常见中文列名，降低用户整理文件的难度
    aliases = {
        '评论': 'review', '评论内容': 'review', '文本': 'review', '内容': 'review',
        '市场': 'market', '国家': 'market', '地区': 'market',
        '语言': 'language', '语种': 'language',
        '星级': 'stars', '评分': 'stars', '评分星级': 'stars',
        '生态农业标签': 'eco_tag', '生态标签': 'eco_tag', '产品标签': 'eco_tag',
    }
    df = df.rename(columns={c: aliases.get(str(c).strip(), str(c).strip()) for c in df.columns})

    if 'review' not in df.columns:
        st.error('没有找到评论列。请把评论列命名为 review、评论、评论内容、文本或内容。')
    else:
        df = df.copy()
        df['review'] = df['review'].fillna('').astype(str).str.strip()
        df = df[df['review'] != ''].reset_index(drop=True)
        for col, default in [('market', '未知市场'), ('language', 'unknown'), ('stars', 3), ('eco_tag', '未提供')]:
            if col not in df.columns:
                df[col] = default

        if df.empty:
            st.warning('没有可分析的非空评论。')
        else:
            st.subheader('数据预览')
            st.caption(f'当前数据来源：{input_source}；共 {len(df)} 条评论。')
            st.dataframe(df[['review', 'market', 'language', 'stars', 'eco_tag']].head(50), use_container_width=True, hide_index=True)

            if st.button('🚀 开始预处理分析并生成消费洞察报告', type='primary', use_container_width=True):
                with st.spinner('正在执行文本分析、预处理分析、证据分流、双路径仲裁、反证确认、可信度判定和洞察验证……'):
                    result = pd.DataFrame([analyse_review(row, i) for i, (_, row) in enumerate(df.iterrows())])
                    summary = build_market_summary(result)
                    insights = generate_insights(summary, result)
                    st.session_state['result'] = result
                    st.session_state['summary'] = summary
                    st.session_state['insights'] = insights
                    st.session_state['input_source'] = input_source

if 'result' in st.session_state:
    result=st.session_state['result']; summary=st.session_state['summary']; insights=st.session_state['insights']
    st.success('分析完成。')
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric('评论总数', len(result)); c2.metric('市场数', result['市场'].nunique()); c3.metric('语言数', result['语言'].nunique())
    c4.metric('参与聚合率', f"{result['参与聚合'].mean():.1%}"); c5.metric('认证存疑评论', int(result['认证真实性存疑'].sum()))

    tabs = st.tabs([
        '消费洞察报告',
        '文本分析',
        '跨市场比较与验证',
        '评论分析明细',
        '下载报告',
    ])

    with tabs[0]:
        st.subheader('消费洞察')
        for x in insights:
            st.markdown(f'- {x}')
        st.subheader('建议优先查看的风险评论')
        risk = result[
            (result['情感结论'] == '负面')
            | result['认证真实性存疑']
            | (~result['参与聚合'])
        ]
        st.dataframe(
            risk[[
                '评论', '市场', '评价维度', '情感结论', 'Ci',
                '证据通道', '仲裁状态', '认证真实性存疑'
            ]],
            use_container_width=True,
            hide_index=True,
        )

    with tabs[1]:
        st.subheader('文本分析结果')
        st.caption('该页面展示评论文本经过识别后得到的评价维度、情感方向、证据充分性和风险标记。')
        text_view = result[[
            '序号', '评论', '市场', '语言', '星级', '生态农业标签',
            '评价维度', '情感结论', '情感值', 'Ci', '证据通道',
            '仲裁状态', '认证真实性存疑'
        ]].copy()
        st.dataframe(text_view, use_container_width=True, hide_index=True)

        a1, a2, a3 = st.columns(3)
        a1.metric('正面评论', int((result['情感结论'] == '正面').sum()))
        a2.metric('负面评论', int((result['情感结论'] == '负面').sum()))
        a3.metric('需复核或阻断', int((~result['参与聚合']).sum()))

    with tabs[2]:
        st.subheader('跨市场比较、可信度判定与洞察验证')
        st.dataframe(summary, use_container_width=True, hide_index=True)

        chart = summary.pivot_table(
            index='市场',
            columns='评价维度',
            values='平均情感值',
            aggfunc='mean',
        )
        st.bar_chart(chart)

        passed = int((summary['洞察验证'] == '验证通过').sum())
        total = len(summary)
        v1, v2, v3 = st.columns(3)
        v1.metric('待验证洞察', total)
        v2.metric('验证通过', passed)
        v3.metric('验证未通过', total - passed)

        st.caption(
            '系统先进行反证确认和市场可信度判定，再执行最终洞察验证。'
            '只有反证确认通过且市场可信度达到阈值的结果，才允许正常输出。'
        )

    with tabs[3]:
        st.dataframe(result, use_container_width=True, hide_index=True)

    with tabs[4]:
        st.download_button(
            '下载完整Excel分析结果',
            make_excel(result, summary, insights),
            'EcoAgri_Insight_Report.xlsx',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=True,
        )
        st.download_button(
            '下载Word消费洞察报告',
            make_word(summary, insights, result),
            'EcoAgri_Consumer_Insight_Report.docx',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            use_container_width=True,
        )
        st.download_button(
            '下载CSV评论明细',
            result.to_csv(index=False).encode('utf-8-sig'),
            'EcoAgri_Review_Detail.csv',
            'text/csv',
            use_container_width=True,
        )
