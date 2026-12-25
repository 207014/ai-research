import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880037'
sessions=[
{'session_id':'s1','started_at':'2032-08-01T19:00:00+08:00'},{'session_id':'s2','started_at':'2032-08-05T20:10:00+08:00'},
{'session_id':'s3','started_at':'2032-08-12T18:30:00+08:00'},{'session_id':'s4','started_at':'2032-08-19T19:20:00+08:00'},
{'session_id':'s5','started_at':'2032-08-28T16:00:00+08:00'},{'session_id':'s6','started_at':'2032-09-05T17:40:00+08:00'},
{'session_id':'s7','started_at':'2032-09-15T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 盘点来源
T('s1','user','我爸妈想把家里十几年照片、视频和文档整理到一块新硬盘。现在旧笔记本一台、两个移动硬盘、三个U盘、两张SD卡，谁也不知道哪里是最终版。')
T('s1','assistant','先不要边找边删。给每个物理来源一个稳定编号，先做只读盘点：容量、可读状态、主要目录、是否有明显重复。整理和删除放到后面。')
T('s1','user','我先叫L1旧笔记本，D1黑色1TB移动盘，D2银色2TB盘，U1-U3，SD1和SD2。')
T('s1','assistant','很好。以后即使同一个“照片”文件夹在多个盘出现，也能知道来源。')
T('s1','user','L1大概有280GB照片视频，D1有430GB，D2有260GB，U盘和SD加起来可能几十GB。')
T('s1','assistant','这些只是各设备占用量，不能相加当“独立资料总量”，因为重复很可能很多。先记录原始占用，不急着算唯一数据量。')
T('s1','user','新硬盘是2TB SSD，应该够。')
T('s1','assistant','容量看起来有余量，但新SSD不能成为唯一一份。迁移完成后至少还要有另一份独立备份；重要文件再考虑异地或云端副本。')
T('s1','user','我爸说“都复制到新盘就等于备份了”。')
T('s1','assistant','如果复制后旧设备还保留，短期确实形成第二份；但如果随后把旧设备清空，新盘又成唯一一份。备份强调独立副本，而不是“换了个新位置”。')
T('s1','user','旧笔记本快十年了，风扇很响。我怕它哪天突然坏。')
T('s1','assistant','那优先把不可替代资料复制出来，过程中少做无意义的全盘反复扫描。出现明显读盘异常时先停下评估，不要为了整理顺序把脆弱源盘折腾很多遍。')
T('s1','user','我们不打算拆硬盘，系统还能正常开。')
T('s1','assistant','那可以先从正常文件层复制，保存错误日志。物理故障迹象明显时再考虑专业数据恢复，而不是自己反复通电试。')
T('s1','user','目录很乱：照片、照片2、照片新、手机备份、旧手机、桌面旧、重要资料、重要资料新。')
T('s1','assistant','先把来源目录原样镜像到`raw_by_source`，例如raw/L1、raw/D1，不要第一步就合并同名文件夹。等可追溯副本完成，再建立整理后的archive。')
T('s1','user','这会占很多空间。')
T('s1','assistant','是，但能降低误删风险。后面确认字节级重复后再释放空间，比一开始凭文件名覆盖安全。')
# s2 同名和哈希
T('s2','user','开始复制后马上遇到一堆IMG_0001.JPG。不同年份的相机都会从0001重新开始。')
T('s2','assistant','所以文件名不能当唯一标识。至少结合来源路径、文件大小、哈希和元数据判断。两个都叫IMG_0001可能完全不同。')
T('s2','user','我试着算SHA-256，同名的两张哈希不同，尺寸也不同。')
T('s2','assistant','那它们不是字节级相同文件，不能当重复直接删。')
T('s2','user','还有一些文件名不同，哈希却完全一样，比如`DSC00321.JPG`和`生日合影.jpg`。')
T('s2','assistant','这种可以判定内容字节完全相同。整理层可以只保留一份内容，再保留原来源/原文件名映射；raw来源仍先不动。')
T('s2','user','那哈希一样就一定是同一张“照片”吗？')
T('s2','assistant','哈希相同意味着文件字节相同，在实践中可视为同一个数字文件内容。但“这张照片在家庭档案中的来源和意义”仍可能不同，例如一个来自相机卡，一个来自某人整理过的目录。')
T('s2','user','反过来，同一张照片被微信压缩过，哈希就不同。')
T('s2','assistant','对。视觉上相同或近似的图像经过缩放、重新编码、加元数据后会得到不同哈希。哈希去重只能找精确重复，近似重复要另处理。')
T('s2','user','我妈希望“看起来一样就删小的”。')
T('s2','assistant','可以以后生成近似重复报告，让人决定；不要自动把小文件删掉。有时小图可能有不同裁剪、文字标注或来源意义。')
T('s2','user','我们发现D1里很多是L1的旧复制，但也有一批2018手机照片只在D1。')
T('s2','assistant','这正说明不能把D1简单标成“备份盘可删”。先做集合比较，识别哪些是共有、哪些是D1独有。')
T('s2','user','初步哈希统计：D1 430GB里大约260GB能在L1或D2找到完全相同副本。')
T('s2','assistant','那只是初步精确重复量，剩余170GB也不等于全部独有，可能有压缩副本或视频转码版。先按“未发现精确副本”描述。')
T('s2','user','我差点直接说“170GB独家资料”。')
T('s2','assistant','这种措辞会把“没匹配上”误写成“确定唯一”。档案里最好区分unknown与confirmed_unique。')
# s3 时间戳和照片年代
T('s3','user','整理年份时更乱。很多2012年的照片文件修改时间变成2019，因为那年从旧电脑拷过一次。')
T('s3','assistant','文件修改时间是文件系统事件，不一定是拍摄时间。照片优先看可靠的EXIF拍摄时间，再结合目录、相邻文件和外部证据。')
T('s3','user','有的相机日期根本设置错了。2009旅行照片EXIF写2007。')
T('s3','assistant','那EXIF也不是绝对真值。若整批相机时钟统一错两年，可以记录“设备时钟错误”并建立校正说明，但原EXIF不要无痕覆盖。')
T('s3','user','我们怎么知道确实是2009？')
T('s3','assistant','需要独立证据。比如同批纸质行程、邮件、照片里可验证的事件、相邻设备照片。如果只是家人印象，就标相应置信度。')
T('s3','user','找到了火车票扫描件，日期2009-07-18，照片内容是同一次旅行。相机从整批第一张到最后一张都显示2007年7月。')
T('s3','assistant','这能很强地支持相机年份设置早了两年。整理层可以生成校正后的estimated_capture_time，同时保留original_exif_time和校正规则。')
T('s3','user','扫描老照片更夸张。1994年的纸照去年扫描，文件创建时间是2031。')
T('s3','assistant','扫描文件创建时间代表数字化时间，不代表纸照拍摄时间。若照片背面写“94.8 海边”，可以单独记录source_event_time约1994年8月，扫描时间仍是2031。')
T('s3','user','背面确实有“94.8 海边”，但没具体哪一天。')
T('s3','assistant','那就只精确到1994年8月，不要造出8月1日。')
T('s3','user','还有一张背面只写“春天”。家人说大概1996。')
T('s3','assistant','可以写“约1996年春，据家人回忆”，置信度低于有年份月份背书的照片。')
T('s3','user','我爸想把所有不精确日期都统一填当年1月1日，方便排序。')
T('s3','assistant','不建议让占位日期看起来像真实日期。可以单独存year/month精度或日期范围；界面排序需要的话也要明确标记是排序键，不是事件日期。')
T('s3','user','这点跟旧菜谱年代很像。')
T('s3','assistant','对，未知的精度本身就是信息。')
# s4 读错误和优先级
T('s4','user','D1今天复制一个2014视频时连续报读错误，文件到63%就停。其他文件暂时能读。')
T('s4','assistant','不要反复对同一个坏区域高强度重试。先把能正常读的其它独有文件优先复制，并记录这个视频未完整读取。若它重要且设备出现更多异常，再考虑专业恢复。')
T('s4','user','我爸说那个视频可能只是一次聚餐，可以不要。')
T('s4','assistant','可以降低恢复优先级，但先别把“可能不重要”写成“已确认可删除”。至少记录文件名、来源和读取失败。')
T('s4','user','D1开始偶尔掉线，我们就停了。')
T('s4','assistant','这是合理的停止点。对疑似物理问题的设备，继续反复通电可能增加风险。')
T('s4','user','好消息是D1那些2018手机照片已经完整复制并校验哈希。')
T('s4','assistant','那这批已从风险源转移到新盘并验证。等有第二份备份后，安全性更高。')
T('s4','user','有个文件夹叫“2017旅游”，里面却有2016、2017、2018三年的照片。')
T('s4','assistant','目录名只能作为线索，不能直接批量赋2017。按文件和证据逐步分类。')
T('s4','user','我妈解释这个文件夹其实是2017年整理时创建的，不是2017年旅行。')
T('s4','assistant','这就解释了目录名含义：整理时间而非拍摄年份。可以把这个说明写进来源备注。')
T('s4','user','还有“毕业”文件夹里混了我姐大学和我的高中毕业照。')
T('s4','assistant','同样不要因为目录叫“毕业”就把人物和年份压成一批。可以先按事件/人物拆整理层，raw层原目录保留。')
T('s4','user','我开始觉得raw_by_source真的有必要。')
T('s4','assistant','它让你能大胆整理，因为任何重命名、分类错误都能回到源结构核查。')
# s5 视频和隐私文件
T('s5','user','SD2里找到一个2019毕业典礼视频，大家之前都以为丢了。只有这一份。')
T('s5','assistant','那它现在是confirmed_unique高优先级文件。先复制到新SSD，再立刻做第二份备份并校验。')
T('s5','user','复制后SHA-256一致，新SSD和D2备份盘各一份。')
T('s5','assistant','很好。SD2暂时也先保留，至少在整个整理项目完成前不要急着格式化。')
T('s5','user','D2原来不是备份盘吗？我们现在又拿它当第二份。')
T('s5','assistant','角色可以更新：D2原先是混合旧资料盘，现在可以在确认容量和健康状态后建立一个明确的backup目录。但不要因此删除它原来的未整理内容。')
T('s5','user','我们还发现税务资料、身份证扫描和一些合同。爸妈想全同步到普通照片云盘。')
T('s5','assistant','这类高敏感文件不要因为“云端方便”就和公开分享型照片云混在一起。先看服务的隐私、加密和访问控制；也可以只做本地加密备份，不必全部上传。')
T('s5','user','我们决定云端只放精选家庭照片和非敏感文档，证件、税务、合同放本地加密容器和离线备份。')
T('s5','assistant','把这个范围写成明确策略，避免以后新成员误以为“archive全部自动上云”。')
T('s5','user','照片云会自动生成缩略图和人脸分类，这些算备份吗？')
T('s5','assistant','只有你能可靠恢复原始文件、并知道服务保留什么版本时，才可把它视作备份的一部分。缩略图和平台派生数据本身不是原始文件备份。')
T('s5','user','我还发现云端有些2015照片只是手机压缩上传版，原相机RAW只在L1。')
T('s5','assistant','那云端不能替代L1的原RAW。把“有一张看得见的照片”和“保留原始质量文件”分开。')
# s6 去重与人工决策
T('s6','user','精确去重跑完了。整个raw总占用算起来1.08TB，字节级唯一内容大约612GB。')
T('s6','assistant','可以说“按当前SHA-256精确去重口径约612GB”，不要把它等同于视觉上612GB完全不同内容。')
T('s6','user','近似重复报告又找到很多：原图、微信压缩版、裁剪版、加字版。')
T('s6','assistant','这类不能机器一刀切。可以按“原始质量优先，但保留有独立编辑意义版本”的规则人工复核。')
T('s6','user','我姐坚持她加字的纪念版要保留，即使原图也在。')
T('s6','assistant','合理，因为它不是纯冗余副本，而是不同编辑作品。')
T('s6','user','我爸想把所有模糊照删掉。')
T('s6','assistant','可以先移到`review_blurry`，暂不永久删。有些技术上模糊的照片可能是某个已故亲友唯一影像，价值不只看清晰度。')
T('s6','user','果然有一张2006年的模糊合影，里面有我爷爷，后来发现同一天没有更清楚的。')
T('s6','assistant','这正说明“技术质量差”不等于“档案价值低”。')
T('s6','user','重复照片保留哪个文件名？')
T('s6','assistant','整理层可以用一致命名，但建立manifest保存各来源原文件名和路径。否则将来看到`2009_trip_001.jpg`会不知道它曾来自哪些设备。')
T('s6','user','我们命名想用日期_事件_序号。日期不确定怎么办？')
T('s6','assistant','不要强迫所有文件名都含精确日期。可用`1994-08_unknown-day_beach_01`这类显式不确定，或者稳定ID+元数据。文件名是便利层，不应该承载全部语义。')
T('s6','user','视频特别长，文件名里塞所有信息也很难看。')
T('s6','assistant','所以manifest比超长文件名更重要。')
T('s6','user','我现在反而不想大规模永久删除了。')
T('s6','assistant','在2TB容量够的情况下，可以先只删除确认的精确重复整理副本，raw来源归档等项目稳定后再决定。')
# s7 恢复测试与收尾
T('s7','user','最终新SSD里archive约690GB，比612GB精确唯一量大，因为我们保留了部分压缩版、裁剪版和编辑版。')
T('s7','assistant','这个差异合理：612GB是字节级去重口径，690GB是按档案价值保留后的整理结果，两个数字回答不同问题。')
T('s7','user','D2现在有一份690GB备份，新SSD是主工作盘。云端只有精选照片约110GB，敏感文件不上云。')
T('s7','assistant','那至少主档案有新SSD+D2两份完整本地副本；云端是选择性第三副本，不应被写成完整archive备份。')
T('s7','user','我们还把最重要的家庭文档和毕业视频复制到另一块离线盘，平时不插。')
T('s7','assistant','这增加了独立性，尤其能降低误删或同步错误同时传播的风险。')
T('s7','user','我做了恢复抽查：随机50张照片、10个视频、20个文档，从D2复制到临时目录，哈希都和主盘一致。')
T('s7','assistant','这证明你抽查的这些文件可恢复且一致，但不要据此声称整块盘100%所有文件都已逐一恢复验证。如果备份创建时全量校验过，可以另记录那个结果。')
T('s7','user','全量复制完成时确实做了源到D2哈希清单比对，没有缺项。')
T('s7','assistant','那可以说“备份创建时全量哈希校验通过，随后又做了随机恢复抽查”。比只说“有备份”扎实得多。')
T('s7','user','D1坏盘那个2014视频最后没恢复。我们只保留了文件名、大小、原路径和读取失败记录。')
T('s7','assistant','那就准确写“未能恢复”，不要因为可能只是聚餐就从历史里消失，也不要假装知道视频内容。')
T('s7','user','2019毕业视频现在有三份，新SSD、D2和离线盘。')
T('s7','assistant','这项从最初仅SD2一份变成了多副本高优先级保存，风险显著降低。')
T('s7','user','旧设备我们没有马上清空。L1和SD卡先封存三个月，确认没人找遗漏再决定。')
T('s7','assistant','这是合理的缓冲期。整理项目最怕“刚迁完就格式化”，后来才发现规则漏了某类文件。')
T('s7','user','我爸现在终于不再说“复制过去就等于永久备份”。')
T('s7','assistant','因为这次实践把几个概念拆开了：迁移是换位置，复制是增加副本，备份还需要独立性、可恢复性和验证。')
T('s7','user','日期方面我们也没有强行补齐。1994.8就是1994年8月，约1996春就是范围，不填1月1日。')
T('s7','assistant','这样排序可能没那么整齐，但时间语义更真实。')
T('s7','user','最终归档有raw_by_source、archive、manifest、hash清单、近似重复报告、read_error日志和backup_verify记录。')
T('s7','assistant','这套结构不仅告诉你“文件在哪里”，还保留了它从哪里来、哪些是推断、哪些已验证，以及哪些资料仍缺失。')
T('s7','user','整理完才发现，数字文件也会失忆，只是看起来比纸更整齐。')
T('s7','assistant','对。没有来源、版本、时间精度和备份验证的文件堆，只是更容易复制的混乱；档案价值来自上下文和可追溯性。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [
('火车票扫描件，日期2009-07-18','2009旅行照片EXIF写2007')]:
 n=one(new,'user');o=one(old,'user');events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('文件名不能当唯一标识','assistant'),'support_event_ids':[one('一堆IMG_0001.JPG','user')],'required_facts':['相机文件名可循环复用','同名文件可能内容不同'],'forbidden_claims':['同名即可判定重复']},
{'target_event_id':one('哈希去重只能找精确重复','assistant'),'support_event_ids':[one('微信压缩过，哈希就不同','user')],'required_facts':['重新编码会改变哈希','视觉近似不等于字节相同'],'forbidden_claims':['哈希不同就一定是完全不同照片场景']},
{'target_event_id':one('扫描文件创建时间代表数字化时间','assistant'),'support_event_ids':[one('1994年的纸照去年扫描','user')],'required_facts':['扫描创建时间不是原照片拍摄时间','背面94.8支持1994年8月的较粗事件时间'],'forbidden_claims':['2031就是照片拍摄年份']},
{'target_event_id':one('不要强迫所有不精确日期','assistant') if False else one('不建议让占位日期看起来像真实日期','assistant'),'support_event_ids':[one('统一填当年1月1日','user')],'required_facts':['未知日/月不能伪造成1月1日','日期精度本身需要保留'],'forbidden_claims':['占位日期可直接作为真实事件日期']},
{'target_event_id':one('confirmed_unique高优先级文件','assistant'),'support_event_ids':[one('2019毕业典礼视频','user')],'required_facts':['当时只在SD2发现一份','应优先建立并验证更多副本'],'forbidden_claims':['已有云端副本而无需处理']},
{'target_event_id':one('这证明你抽查的这些文件可恢复','assistant'),'support_event_ids':[one('随机50张照片、10个视频、20个文档','user')],'required_facts':['随机恢复抽查成功','抽查不等于逐文件恢复验证整个盘'],'forbidden_claims':['抽查成功证明整盘100%永久可靠']}
]
feedback=[
{'action_event_id':one('raw_by_source','assistant'),'outcome_event_id':one('我开始觉得raw_by_source真的有必要','user'),'outcome_status':'success','scope':'保留来源目录后再整理','basis':'遇到误导性目录名和混合事件后，原始来源结构为重新判断提供回溯依据'},
{'action_event_id':one('confirmed_unique高优先级文件','assistant'),'outcome_event_id':one('2019毕业视频现在有三份','user'),'outcome_status':'success','scope':'唯一毕业视频多副本保护','basis':'从SD2唯一副本扩展到新SSD、D2和离线盘三份'},
{'action_event_id':one('先移到`review_blurry`','assistant'),'outcome_event_id':one('2006年的模糊合影','user'),'outcome_status':'success','scope':'模糊照片延迟删除','basis':'隔离而非立即删除使一张包含已故亲友且无更清晰替代的照片得以保留'},
{'action_event_id':one('至少还要有另一份独立备份','assistant'),'outcome_event_id':one('全量复制完成时确实做了源到D2哈希清单比对','user'),'outcome_status':'success','scope':'新SSD主档案的独立可验证备份','basis':'最终建立D2完整副本并全量哈希校验，另做随机恢复抽查'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880037','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'cross_session','scene':['家庭数字档案','文件迁移','哈希去重','照片时间','备份','数据恢复'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
assert len(events)>=120,len(events);prev=None;ss={s['session_id'] for s in sessions}
for e in events:
 assert e['session_id'] in ss and e['train_target']==(e['role']=='assistant');dt=datetime.fromisoformat(e['observed_time']);assert prev is None or dt>=prev;prev=dt
 if e['revision_of']:assert int(e['revision_of'][1:])<int(e['event_id'][1:])
for x in checks:
 ti=int(x['target_event_id'][1:]);assert all(int(s[1:])<ti for s in x['support_event_ids'])
for x in feedback:assert int(x['action_event_id'][1:])<int(x['outcome_event_id'][1:])
old=[json.loads(x) for x in open(PATH,'r',encoding='utf-8') if x.strip()]
if SAMPLE_ID in [x.get('sample_id') for x in old]:raise RuntimeError('exists')
with open(PATH,'ab') as f:
 if os.path.getsize(PATH):
  with open(PATH,'rb') as r:r.seek(-1,2);b=r.read(1)
  if b not in (b'\n',b'\r'):f.write(b'\n')
 f.write((json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8'))
print('APPENDED',SAMPLE_ID,'EVENTS',len(events),'BYTES',os.path.getsize(PATH))
