import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
objs=[]
for line in p.open('r',encoding='utf-8'):
    if line.strip(): objs.append(json.loads(line))
for o in objs:
    sid=o.get('sample_id')
    if sid=='xm_chat_880007':
        o['checks']=[
            {"target_event_id":"e56","support_event_ids":["e53","e55"],"required_facts":["周五菜单为带骨鸡腿","固体残余指标受不可食部分影响"],"forbidden_claims":["周五更高证明学生更浪费"]},
            {"target_event_id":"e112","support_event_ids":["e53","e111"],"required_facts":["正式三天合计44.9公斤","合计665个托盘","约67.5克/托盘"],"forbidden_claims":["67.5克等于每名学生浪费量","该指标等于可食食物浪费"]},
            {"target_event_id":"e134","support_event_ids":["e112","e133"],"required_facts":["分母实际是托盘而非学生","应将统计单位更正为每个进入样本的回收托盘"],"forbidden_claims":["把单位错误说成纯措辞问题"]},
            {"target_event_id":"e158","support_event_ids":["e154","e155","e157"],"required_facts":["一号口缺前一周基线","试行周菜单构成发生变化","暂不能确认下降由小份措施造成"],"forbidden_claims":["小份措施已被随机对照实验证明有效"]}
        ]
        o['feedback_links']=[
            {"action_event_id":"e50","outcome_event_id":"e53","outcome_status":"success","scope":"本次食堂回收口试测与正式数据分离","basis":"试测被单独保留，后续正式三天另行记录，没有把流程仍在变化的试测直接并入正式数据"},
            {"action_event_id":"e138","outcome_event_id":"e171","outcome_status":"success","scope":"本次校报报道的数据单位更正与上下文补充","basis":"线上版完成修订，后续纸版更正栏也实际刊出"},
            {"action_event_id":"e154","outcome_event_id":"e155","outcome_status":"partial","scope":"二号回收口小份优先试行期间的比较设计","basis":"后续同时记录了二号口和一号口，但一号口缺试行前基线，因此比较信息增加但仍不能确认净因果效果"}
        ]
    elif sid=='xm_chat_880008':
        o['checks']=[
            {"target_event_id":"e12","support_event_ids":["e9","e11"],"required_facts":["后轮轮圈呈蛇形横摆","轴心未发现明显松旷","当前更像轮圈校正问题而非已确认轮毂报废"],"forbidden_claims":["已经确认轮毂损坏"]},
            {"target_event_id":"e92","support_event_ids":["e89","e91"],"required_facts":["整个鹅颈把立可相对前轮方向错开","未解决转向夹持问题前不应试骑"],"forbidden_claims":["只需继续低速试骑观察"]},
            {"target_event_id":"e106","support_event_ids":["e33","e103","e105"],"required_facts":["未装新链时不能确认旧飞轮一定会跳","新链负载下集中在特定齿片跳动后旧飞轮磨损判断增强"],"forbidden_claims":["一开始就已证明旧飞轮必坏"]},
            {"target_event_id":"e136","support_event_ids":["e133","e135"],"required_facts":["累计骑行超过120公里","增加四分之一圈线张力后七档恢复顺畅"],"forbidden_claims":["所有变速慢都应固定增加四分之一圈张力"]}
        ]
        o['feedback_links']=[
            {"action_event_id":"e64","outcome_event_id":"e65","outcome_status":"success","scope":"本次新链安装后的后拨走线修正","basis":"按导轮正确路径重新穿链后，用户反馈异常摩擦声明显消失"},
            {"action_event_id":"e94","outcome_event_id":"e97","outcome_status":"success","scope":"本车鹅颈把立与转向系统的店内复核","basis":"店内清洁调整后把立固定、头碗间隙消失且转向顺畅"},
            {"action_event_id":"e108","outcome_event_id":"e133","outcome_status":"success","scope":"本车新链配旧飞轮在负载下跳链后的飞轮更换决策","basis":"更换飞轮后中等负载不再跳，后续35公里及累计120多公里均未反馈再次跳链"},
            {"action_event_id":"e118","outcome_event_id":"e119","outcome_status":"success","scope":"本次后V刹轻微周期性蹭圈","basis":"按建议先居中刹臂间隙后，用户反馈蹭声消失"}
        ]
with p.open('w',encoding='utf-8',newline='\n') as f:
    for o in objs:
        f.write(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n')
print('rewritten',len(objs),'objects','bytes',p.stat().st_size)
