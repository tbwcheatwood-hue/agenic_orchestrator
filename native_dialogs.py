"""Native dialogs and notifications - imported lazily."""

def pick_folder(title: str, parent=None) -> str:
    """Native folder picker dialog."""
    try:
        import gi
        gi.require_version('Gtk', '3.0')
        from gi.repository import Gtk
        dialog = Gtk.FileChooserDialog(
            title=title,
            parent=parent,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
            buttons=("Cancel", Gtk.ResponseType.CANCEL, "Select", Gtk.ResponseType.OK),
        )
        response = dialog.run()
        path = dialog.get_filename() if response == Gtk.ResponseType.OK else None
        dialog.destroy()
        return path
    except Exception as e:
        print(f"Pick folder failed: {e}")
        return None

def save_file(title: str, suggested_name: str, content: str, parent=None) -> bool:
    """Native file save dialog."""
    try:
        import gi
        gi.require_version('Gtk', '3.0')
        from gi.repository import Gtk
        dialog = Gtk.FileChooserDialog(
            title=title,
            parent=parent,
            action=Gtk.FileChooserAction.SAVE,
            buttons=("Cancel", Gtk.ResponseType.CANCEL, "Save", Gtk.ResponseType.OK),
        )
        dialog.set_current_name(suggested_name)
        response = dialog.run()
        if response == Gtk.ResponseType.OK:
            path = dialog.get_filename()
            dialog.destroy()
            try:
                with open(path, 'w') as f:
                    f.write(content)
                return True
            except Exception as e:
                print(f"Save failed: {e}")
                return False
        dialog.destroy()
        return False
    except Exception as e:
        print(f"Save file failed: {e}")
        return False

def notify(title: str, body: str, urgency: str = "normal") -> bool:
    """Send desktop notification via libnotify."""
    try:
        import gi
        gi.require_version('Notify', '0.7')
        from gi.repository import Notify
        if not Notify.is_initted():
            Notify.init("AI Swarm Engine")
        notification = Notify.Notification.new(title, body, "dialog-information")
        notification.set_urgency({
            "low": Notify.Urgency.LOW,
            "normal": Notify.Urgency.NORMAL,
            "critical": Notify.Urgency.CRITICAL
        }.get(urgency, Notify.Urgency.NORMAL))
        notification.show()
        return True
    except Exception as e:
        print(f"Notification failed: {e}")
        # Fallback to notify-send
        try:
            import subprocess
            subprocess.run(["notify-send", "-u", urgency, title, body], check=False)
            return True
        except Exception:
            return False
