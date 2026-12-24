/* Buttons, the on-screen keyboard and the HOME menu. */
#ifndef SYS_H
#define SYS_H

void sys_init(void);
int sys_exiting(void); /* the user chose to quit from the HOME menu */

void pad_poll(void);
int pad_pressed(unsigned buttons); /* went down since the last poll */
int pad_repeat(unsigned buttons);  /* the same, but repeats while held */
float pad_x(void); /* the analog stick, -1 to 1 */
float pad_y(void);

/* Opens the on-screen keyboard. Returns 1 if the user entered some text. */
int sys_keyboard(const char *title, char *text, int size);

#endif
