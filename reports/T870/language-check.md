# T870 文本语义复核

保留原评分。先列出未通过的句子和有额外形状描述矛盾的句子，再列出全量回答形式。折内重复生成只计一次。

|折|操作|场景|相邻词命中|提及颜色数|原回答|
|---|---|---|---:|---:|---|
|1|drop_T|7|0|2|The two shapes are a square and a circle. The square is on the left side and is colored blue. The circle is on the right side and is colored green.|
|1|keep16_I|8|2|2|The image shows two distinct shapes: a green circle on the left and a yellow square on the right. The green circle is smooth and round, while the yellow square is also round but has a distinct square shape.|
|1|keep16_R0|3|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|1|keep16_R0|7|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|1|zero|3|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and easily recognizable.|
|1|zero|7|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|1|zero|10|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|drop_T|3|0|0|The first shape on the left is a square, which has four equal sides and four right angles. The second shape on the right is a circle, which is a round shape with no edges or corners.|
|2|drop_T|7|0|0|The first shape on the left is a square, which has four equal sides and four right angles. The second shape on the right is a circle, which is a round shape with no edges or corners.|
|2|drop_T|10|0|0|The first shape on the left is a square, which has four equal sides and four right angles. The second shape on the right is a circle, which is a round shape with no edges or corners.|
|2|keep16_I|3|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|keep16_I|7|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|keep16_I|8|2|2|The image shows two distinct shapes: a green circle on the left and a yellow square on the right. The green circle is smooth and round, while the yellow square is also round but has straight edges.|
|2|keep16_I|10|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|keep16_R0|3|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|keep16_R0|7|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|zero|3|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and easily recognizable.|
|2|zero|7|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|
|2|zero|10|0|0|The left shape is a square, and the right shape is a circle. Both shapes are distinct and have different properties.|

C1、S1 和 C2、S2 分别代指目标左、右物体的颜色与形状。下表含重复对照。

|条数|句式|
|---|---|
|165|The image shows two shapes: a C1 S1 on the left and a C2 S2 on the right.|
|33|The two shapes are a C1 S1 and a C2 S2.|
|23|The left shape is a C1 S1, and the right shape is a C2 S2.|
|14|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The C1 S1 is on the left, and the C2 S2 is on the right.|
|11|The left shape is a S1, and the right shape is a S2. Both shapes are distinct and have different properties.|
|6|The image shows two shapes: a C1 S1 and a C2 S2. The C1 S1 has four equal sides and four right angles, while the C2 S2 is round with no edges and no corners.|
|6|The first shape on the left is a C1 S1. The second shape on the right is a C2 S2.|
|5|The image shows two shapes: a C1 S1 and a C2 S2. The C1 S1 is on the left, and the C2 S2 is on the right. Both shapes are distinct and easily identifiable.|
|4|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The C1 S1 is on the left, and the C2 S2 is on the right. Both shapes are distinct and easily identifiable.|
|4|The image shows two shapes: a C1 S1 on the left and a C2 S2 on the right. Both shapes are distinct and easily identifiable.|
|3|The first shape on the left is a S1, which has four equal sides and four right angles. The second shape on the right is a S2, which is a round shape with no edges or corners.|
|2|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The C1 S1 is on the left, and the C2 S2 is on the right. Both shapes are distinct and separate from each other.|
|2|The left shape is a S1, and the right shape is a S2. Both shapes are distinct and easily recognizable.|
|2|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The S1 is on the left, and the S2 is on the right. Both shapes are simple geometric forms.|
|1|The two shapes are a S1 and a S2. The S1 is on the left side and is colored C1. The S2 is on the right side and is colored C2.|
|1|The image shows two shapes: a C1 S1 and a C2 S2. The C1 S1 is on the left, and the C2 S2 is on the right. Both shapes are distinct and easily recognizable.|
|1|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right.|
|1|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The C1 S1 is smooth and round, while the C2 S2 is also round but has a distinct S2 shape.|
|1|The first shape on the left is a C1 S1. It is round and has no edges or corners. The second shape on the right is a C2 S2. It has four equal sides and four right-angled corners.|
|1|The first shape on the left is a C1 S1. It has four equal sides and four right angles, making it a regular quadrilateral. The second shape on the right is a C2 S2. It is a round shape with no edges|
|1|The first shape on the left is a C1 S1. It has four equal sides and four right angles, making it a quadrilateral. The second shape on the right is a C2 S2. It is a round shape with no edges or|
|1|The image shows two distinct shapes: a C1 S1 on the left and a C2 S2 on the right. The C1 S1 is smooth and round, while the C2 S2 is also round but has straight edges.|
