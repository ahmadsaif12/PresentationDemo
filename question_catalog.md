# Question Catalogue (chat testing checklist)

Questions users can ask the chat. Tick a box once the answer is verified.

Data sources:
- **Sales register** (`DatewiseMonthlySalesRegister`): `Month_Name, Date, Vmiti, Pshortname, Pdesc, Grpshortname, Grpdesc, Qty, Value` - item-wise, NO party column.
- **Finance** (`AccountTransaction` / `MobileFinanceReport`): voucher/ledger rows with `VNo, VDate, Source, GlDesc/Ledger, GrpDesc, Catagory, LocalDrAmt, LocalCrAmt` - NO item column.

---

## Sales data (item-wise) - needs the sales register API

- [ ] Kun mahina ma kun group/brand sabbhanda dherai bikyo (month x group table).
- [ ] Har mahina ko top 3 item.
- [ ] Item/group ko sales mahina-by-mahina badhyo ki ghatyo (growth % har mahina).
- [ ] Quarter-wise sales (Shrawan-Ashwin, Kartik-Poush, Magh-Chaitra, Baishakh-Ashadh).
- [ ] First half vs second half year ko tulana.
- [ ] Pahilo 6 mahina vs pachhilo 6 mahina ko sales.
- [ ] Kun group ko sales badhdai chha, kun ko ghatdai chha.
- [ ] Total sales ko 80% kun kun item bata aayo (Pareto / ABC analysis).
- [ ] A-class (top), B-class (middle), C-class (kam) item ko list.
- [ ] Highest average rate bhayeko 10 item, lowest rate bhayeko 10 item.
- [ ] Euta item ko rate mahina anusar change bhayo ki (price change check).
- [ ] Qty dherai tara Value kam bhayeko item (sasto, dherai bikne).
- [ ] Qty kam tara Value dherai bhayeko item (mahango item).
- [ ] Euta mahina ma matra bikeko item ko list (one-time item).
- [ ] Sabai 12 mahina ma bikeko item ko list (regular item).
- [ ] Kunai mahina ma bikena tara arko mahina ma bikyo bhanne item (gap item).
- [ ] Item code (Pshortname) bata item khojne, naam bata code khojne.
- [ ] Naya item (pahilo choti bikeko mahina) ra band bhayeko item (last bikeko mahina).
- [ ] Group ma kati ota alag item chha, ra kati ota bikyo.
- [ ] Euta group bhitra item-wise % share.
- [ ] Duplicate jasto naam bhayeko item (naam fark, code same ya code fark, naam same).
- [ ] Zero Qty ya negative Value bhayeko row (return ya data galti check).
- [ ] Mahina anusar average sales per item.
- [ ] Pratyek mahina ko total Qty ra total Value ko summary table.
- [ ] Kunai specific rakam (jastai Rs. 5 lakh) bhanda badhi sales bhayeko item.
- [ ] Sales target (user le dinchha) bhanda kati badhi/kam bhayo.
- [ ] Next mahina ko estimate (past trend bata simple average, "estimate" bhanera).

## Voucher / ledger data - needs the finance API

- [ ] Party-wise total Dr, Cr ra balance (sabai party ko ek table).
- [ ] Party ko outstanding (Dr balance) ko list, ranked by amount.
- [ ] Source anusar voucher count (SB kati, CB kati).
- [ ] Mahina anusar voucher count ra amount.
- [ ] Euta date range ko sabai transaction.
- [ ] Date anusar daily summary (kun din kati sales, kati receipt).
- [ ] Euta voucher ko Dr/Cr entry sabai (journal view).
- [ ] Sales ra Receipt ko tulana (kati bill garyo, kati paayo, collection %).
- [ ] Collection % = Receipt / Sales x 100.
- [ ] Discount %: Discount / Sales Revenue x 100, voucher-wise ra total.
- [ ] VAT %: VAT / (Sales - Discount) x 100, 13% milyo ki check.
- [ ] Net sales = Sales Revenue - Discount, ra VAT sahit gross total.
- [ ] Account group anusar total (Income, Expenditure, Current Assets, Other Liabilities).
- [ ] Category anusar (Customer, Cash Book, Other) total.
- [ ] Expense ko list ra total (Office Expenses, Discount).
- [ ] Cash In Hand ko din-by-din balance.
- [ ] Kunai Narration khali bhayeko voucher ko list.
- [ ] Voucher number ma gap (jastai 0001, 0002, 0004 ma 0003 chhutyo ki).
- [ ] Duplicate voucher number ya duplicate entry check.
- [ ] Round figure bhayeko entry (jastai 5000.00 ekdam) ko list.
- [ ] Euta voucher ma Customer Dr = Sales + VAT - Discount milyo ki check.
- [ ] Trial balance jasto: sabai GlDesc ko total Dr, Cr ra balance.
- [ ] Profit estimate: Income - Expenditure (data ma bhayesamma, "estimate" bhanera).

## Unclear / not in data - AI must say the field is missing

- [ ] Customer-wise ya salesman-wise sales (sales data ma party name chhaina).
- [ ] Profit margin ya cost (cost/rate field chhaina).
- [ ] Stock balance ya item ledger (In/Out Qty chhaina).
- [ ] Aging (30/60/90 din) report (due date chhaina).
- [ ] Opening balance (data ma chhaina bhane 0 maneko bhanera bhannu).
