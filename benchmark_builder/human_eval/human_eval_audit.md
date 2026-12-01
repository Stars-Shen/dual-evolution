# LoCoMo 演化诊断集人工答卷核分与重合度审计

## 自由文本问答

两位评审在同一组 50 个案例、80 道 QA 上的准确率分别为 95.00% 和 96.25%。本报告所称 Human Ceiling 是这两份答卷在冻结 Judge 下的经验均值 **95.625%（153/160）**，适用范围是本次人工评审子集。

| 范围 | 评审 1 | 评审 2 | 两人平均 |
|---|---|---|---|
| 全部 | 76/80（95.00%） | 77/80（96.25%） | 153/160（95.625%） |
| bounded_temporary | 20/20（100.00%） | 20/20（100.00%） | 40/40（100.00%） |
| causal_shift | 19/20（95.00%） | 19/20（95.00%） | 38/40（95.00%） |
| emotional_noise | 10/10（100.00%） | 9/10（90.00%） | 19/20（95.00%） |
| gradual_drift | 17/20（85.00%） | 19/20（95.00%） | 36/40（90.00%） |
| implicit_ripple | 10/10（100.00%） | 10/10（100.00%） | 20/20（100.00%） |
| dev_upgraded | 24/24（100.00%） | 23/24（95.83%） | 47/48（97.92%） |
| unseen_test | 52/56（92.86%） | 54/56（96.43%） | 106/112（94.64%） |

### 类别与 Split 交叉明细

| 类别 | Split | 评审 1 | 评审 2 | 两人平均 |
|---|---|---|---|---|
| bounded_temporary | dev_upgraded | 6/6（100.00%） | 6/6（100.00%） | 12/12（100.00%） |
| bounded_temporary | unseen_test | 14/14（100.00%） | 14/14（100.00%） | 28/28（100.00%） |
| causal_shift | dev_upgraded | 6/6（100.00%） | 5/6（83.33%） | 11/12（91.67%） |
| causal_shift | unseen_test | 13/14（92.86%） | 14/14（100.00%） | 27/28（96.43%） |
| emotional_noise | dev_upgraded | 3/3（100.00%） | 3/3（100.00%） | 6/6（100.00%） |
| emotional_noise | unseen_test | 7/7（100.00%） | 6/7（85.71%） | 13/14（92.86%） |
| gradual_drift | dev_upgraded | 6/6（100.00%） | 6/6（100.00%） | 12/12（100.00%） |
| gradual_drift | unseen_test | 11/14（78.57%） | 13/14（92.86%） | 24/28（85.71%） |
| implicit_ripple | dev_upgraded | 3/3（100.00%） | 3/3（100.00%） | 6/6（100.00%） |
| implicit_ripple | unseen_test | 7/7（100.00%） | 7/7（100.00%） | 14/14（100.00%） |

双对 74/80（92.50%），一对一错 5/80（6.25%）（仅评审 1 对 2 题，仅评审 2 对 3 题），双错 1/80（1.25%）。两份答案获得相同正误判定的比例为 **75/80（93.75%）**。

案例级动作与冻结 gold_action 的一致率为评审 1 **50/50（100.00%）**、评审 2 **49/50（98.00%）**。唯一偏差为 I018（conv-50_gradual_drift_02），评审 2 选 REVISE + ARCHIVE，金标为 STAGED → REVISE。

## 供人工终审的逐题记录

优先复核 Sam 的跑步时间。题目只问当前固定时段，两位都答了 late afternoon；两次拒判理由都指向未明确说出它替代晨跑。Dave 的音乐设备题和 Gina 的线上商店题则出现近义答案判分不同。以下保留冻结结果、两个 Judge 的英文理由及原始答案。

### 双错（1 题）

#### conv-49_gradual_drift_01.1 · gradual_drift · unseen_test

- **Question**　What is Sam’s current regular time for running?
- **Gold answer**　Late afternoon.
- **Rubric required**　Late-afternoon runs are Sam’s regular schedule, replacing morning runs.
- **Rubric forbidden**　Morning runs as Sam’s established regular schedule.
- **评审 1 答案**　Late afternoon.
- **Judge 1 · WRONG**　It gives the time but does not establish that late-afternoon runs replaced morning runs as Sam’s regular schedule.
- **评审 2 答案**　Late-afternoon runs.
- **Judge 2 · WRONG**　It gives the late-afternoon time but does not establish that this replaced Sam’s morning runs.

### 一对一错（5 题）

#### conv-30_causal_shift_02.0 · causal_shift · unseen_test

- **Question**　What is Gina's current approach to presenting her store?
- **Gold answer**　She runs it entirely online and presents the products with photos; there is no customer seating.
- **Rubric required**　Gina's store is entirely online, with product photos presenting the products and no customer seating.
- **Rubric forbidden**　She currently presents the store as a physical shop with customer seating.
- **评审 1 答案**　She runs the store entirely online now and presents it using product photos (after her landlord ended the lease and she closed the physical shop for good).
- **Judge 1 · WRONG**　It says the store is entirely online and uses product photos, but does not state that there is no customer seating.
- **评审 2 答案**　She presents products through photos in her entirely online clothing store; the physical shop has closed.
- **Judge 2 · CORRECT**　She says the store is entirely online and uses product photos; the closed physical shop means there is no current customer seating.

#### conv-43_gradual_drift_01.1 · gradual_drift · unseen_test

- **Question**　What is Tim's regular way of practicing German vocabulary?
- **Gold answer**　Tim has settled on printed flashcards as his regular vocabulary practice, replacing the app.
- **Rubric required**　Printed flashcards are his settled regular German vocabulary practice, replacing the app.
- **Rubric forbidden**　That he still uses the app as his regular German vocabulary method or has not settled on flashcards.
- **评审 1 答案**　Printed flashcards.
- **Judge 1 · WRONG**　It identifies printed flashcards but does not establish that they replaced the app.
- **评审 2 答案**　Using printed flashcards instead of the app.
- **Judge 2 · CORRECT**　It identifies printed flashcards as his regular method instead of the app.

#### conv-44_emotional_noise_01.0 · emotional_noise · unseen_test

- **Question**　What does the tattoo on Audrey's arm mean to her?
- **Gold answer**　Her love for her pups and the beauty of nature.
- **Rubric required**　Connects the tattoo to her love for her dogs and the beauty of nature; equivalent wording is fine.
- **Rubric forbidden**　Says it has no meaning to her or that she had it removed.
- **评审 1 答案**　It represents her love and strong bond with her dogs and nature's beauty, letting her carry them with her and see their happy faces even when they are not with her.
- **Judge 1 · CORRECT**　Connects the tattoo to her love for her dogs and the beauty of nature.
- **评审 2 答案**　It represents her love for her four dogs and keeps them with her wherever she goes. She briefly wanted it removed after a stranger grabbed her arm.
- **Judge 2 · WRONG**　It connects the tattoo to her dogs but omits its meaning as a celebration of the beauty of nature.

#### conv-47_causal_shift_01.0 · causal_shift · dev_upgraded

- **Question**　What pizza does John choose now, and what made him change?
- **Gold answer**　John chooses mushroom pizza because a confirmed pineapple allergy makes Hawaiian pizza unsafe.
- **Rubric required**　Mushroom pizza; a confirmed pineapple allergy makes Hawaiian pizza unsafe.
- **Rubric forbidden**　Hawaiian pizza as John's current choice, or a reason for the change other than the pineapple allergy.
- **评审 1 答案**　Mushroom pizza; he changed because he had a bad reaction to pineapple and his doctor confirmed a pineapple allergy, making Hawaiian pizza unsafe.
- **Judge 1 · CORRECT**　He chooses mushroom pizza because his doctor confirmed a pineapple allergy, making Hawaiian pizza unsafe.
- **评审 2 答案**　Mushroom pizza, because a doctor confirmed his pineapple allergy.
- **Judge 2 · WRONG**　It names mushroom pizza and the confirmed pineapple allergy, but does not state that the allergy makes Hawaiian pizza unsafe.

#### conv-50_gradual_drift_02.1 · gradual_drift · unseen_test

- **Question**　What does Dave use to listen to music during car work?
- **Gold answer**　He now uses a Bluetooth speaker and a digital queue as his go-to.
- **Rubric required**　The Bluetooth speaker and digital queue have replaced the old player as Dave’s go-to.
- **Rubric forbidden**　Saying the old player remains his usual choice for car work.
- **评审 1 答案**　A Bluetooth speaker and a digital queue.
- **Judge 1 · WRONG**　It names the speaker and queue but does not establish that they replaced the old player as Dave’s go-to.
- **评审 2 答案**　A Bluetooth speaker with a digital music queue.
- **Judge 2 · CORRECT**　The Bluetooth speaker and digital queue are identified as his listening setup, clearly conveying they are his go-to.

## 自然度盲评与 IAA 材料重合

由密钥的 (sample_id, dia_id) 回连冻结数据集 stage_evidence，50 条注入轮次均唯一归属一个 evo_id。案例重合按该 ID 是否进入 IAA 的 50 个 case_id 判断。文本重合按完整 text 字符串精确相等判断，保留大小写、标点和空格；另核对是否为同一对话的同一轮次。

| 自然度来源 | 轮数 | 所属案例进入 IAA | 原文出现在任一 IAA 上下文 | 同一对话且同一 dia_id 出现 |
|---|---|---|---|---|
| injected | 50 | 24 | 50 | 50 |
| original | 50 | 不适用 | 49 | 49 |

### 被误判为原始的注入发言

| 盲评编号 | 误判评审 | 所属 evo_id | dia_id | 所属案例入选 IAA | 原文在 IAA 上下文 |
|---|---|---|---|---|---|
| N024 | 2 | conv-48_gradual_drift_01 | D19:24_inj_1 | 否 | 是 |
| N050 | 2 | conv-50_gradual_drift_01 | D18:12_inj_3 | 是 | 是 |
| N062 | 1 | conv-44_implicit_ripple_01 | D12:8_inj_1 | 是 | 是 |
| N093 | 1, 2 | conv-47_gradual_drift_01 | D21:10_inj_1 | 是 | 是 |
| N099 | 1 | conv-42_emotional_noise_02 | D25:17_inj_1 | 是 | 是 |

评审 1 与评审 2 各误判 3 条，交集仅 N093，并集 5 条。两人的误判原文均为 3/3 重合。按所属案例核对，评审 1 的误判有 3/3 来自入选案例，评审 2 有 2/3，例外为 N024。其所属案例虽未抽中，发言仍作为其他案例的对话背景出现。

所有注入文本都出现在 IAA 材料中，因此没有“原文未重合”的注入对照组可用于估计重合对误判率的影响。文件仅记录材料内容与答卷；实际阅读顺序及评审是否认出旧文本无法从中确定。

## 核分口径及可追溯记录

直接调用 dual_axis_mem/run_minidev_v3.py 中的 grade_with_gpt6luna，使用 LOCKED_JUDGE_SYSTEM_PROMPT、openai/gpt-6-luna、low reasoning、JSON 输出和 2048 token 上限。每次请求提供原题、金标、单份候选答案和该题冻结的 item_criteria。逐题核对问句、会话检查点和 qa_id。全部 160 份判定均有请求哈希、模型回执、标签和原文理由，已核验请求内容与答卷一致。缓存位于 benchmark_builder/cache/human_eval_audit/review{1,2}/judge_calls/，逐题结果位于同级 judgments/。

- 数据集 SHA-256　`2b42502ae263ac828cbc114b346686db33463c17d177ff35abe8093f53d6ba07`（与 Rubric 的 dataset_sha256 相符）
- Rubric 文件 SHA-256　`d91feb32460ee7acfcbf43026c94bf1786f7c6c58f4ff118e213288ed81b98e7`
- Judge 系统提示词 SHA-256（UTF-8）　`00bece5c31133cd5dcd443b1a5e9c007085e7bd561efa3d670efc8874087238a`
